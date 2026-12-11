"""
detector.py - ties the camera frame, MediaPipe, the geometry and the engine together.

    frame -> (low-light boost) -> Face Mesh landmarks
          -> EAR / MAR / head pose  (metrics.py)
          -> FatigueEngine          (engine.py)  -> risk level
          -> HUD overlay drawn on the frame

If MediaPipe's legacy `solutions` API is missing or broken (which happened with
newer MediaPipe releases) the detector degrades to an OpenCV Haar-cascade
backend instead of crashing.
"""
import logging
import threading
import time

import cv2
import numpy as np

from . import metrics as M
from .config import Config
from .engine import FatigueEngine

log = logging.getLogger("drowseguard")

try:
    import mediapipe as mp  # type: ignore
    # `import mediapipe` can succeed while `mp.solutions` is missing (newer
    # builds), so check the attribute instead of only catching ImportError.
    MEDIAPIPE_AVAILABLE = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:  # ImportError, or a broken install (protobuf/numpy clash)
    mp = None
    MEDIAPIPE_AVAILABLE = False

if not MEDIAPIPE_AVAILABLE:
    log.warning("MediaPipe Face Mesh unavailable - using the Haar-cascade fallback "
                "(no EAR/MAR/head pose). Install mediapipe==0.10.14 for full features.")

# BGR colours for the HUD
STATUS_COLORS = {
    "Awake": (0, 200, 80), "Eyes Open": (0, 200, 80),
    "Warning": (0, 170, 255),
    "DROWSY": (0, 60, 255), "Distracted": (0, 60, 255), "Eyes Closed": (0, 60, 255),
    "No Face": (110, 110, 110),
    "Calibrating": (255, 150, 0),
}
CRITICAL_TEXT = {"DROWSY": "WAKE UP!", "Distracted": "EYES ON THE ROAD!",
                 "No Face": "DRIVER NOT VISIBLE!"}


def _text(frame, txt, org, scale=0.6, color=(255, 255, 255), thick=1):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class DrowsinessDetector:
    def __init__(self, cfg=None, auto_calibrate=True):
        self.cfg = cfg or Config()
        self.use_mediapipe = MEDIAPIPE_AVAILABLE
        # Calibration needs EAR/pose, which only the MediaPipe backend provides.
        self.engine = FatigueEngine(self.cfg, auto_calibrate=auto_calibrate and self.use_mediapipe)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._static_lock = threading.Lock()
        self._static_mesh = None

        if self.use_mediapipe:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,        # more precise eyelid/iris landmarks
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            self._load_haar()

    # -------------------------------------------------------------- control
    def reset(self, keep_calibration=True):
        self.engine.reset(keep_calibration=keep_calibration)

    def recalibrate(self):
        if self.use_mediapipe:
            self.engine.start_calibration()

    def close(self):
        if self.use_mediapipe:
            self.face_mesh.close()
            if self._static_mesh is not None:
                self._static_mesh.close()

    # --------------------------------------------------------------- live
    def process_frame(self, frame, timestamp=None):
        """
        Analyse one video frame. `timestamp` (seconds) is optional: leave it out
        for a live camera (wall clock is used); pass video time when processing
        a file faster than real time so the time-based rules stay correct.
        """
        now = time.monotonic() if timestamp is None else timestamp
        if self.use_mediapipe:
            return self._process_mediapipe(frame, now)
        return self._process_haar(frame, now)

    def _prepare(self, frame):
        """Returns (image for detection, brightness, low_light_flag)."""
        brightness = M.mean_brightness(frame)
        low = brightness < self.cfg.low_light_brightness
        return (M.enhance_low_light(frame, self._clahe) if low else frame), brightness, low

    def _measure(self, landmarks, w, h):
        """Landmarks -> EAR, MAR, head pose (+ the pixel points we need)."""
        # z is predicted by MediaPipe on (roughly) the same scale as x, so z * w is in pixels
        pts = {i: (landmarks[i].x * w, landmarks[i].y * h, landmarks[i].z * w)
               for i in M.NEEDED_LANDMARKS}
        left = M.eye_aspect_ratio([pts[i] for i in M.LEFT_EYE])
        right = M.eye_aspect_ratio([pts[i] for i in M.RIGHT_EYE])
        asym = abs(left - right) > self.cfg.ear_asymmetry_limit
        # If one eye looks very different it is probably occluded (glare,
        # hand, hair): trust the more open eye rather than the average.
        ear = max(left, right) if asym else (left + right) / 2.0
        return {
            "pts": pts, "ear": ear, "asym": asym,
            "mar": M.mouth_aspect_ratio([pts[i] for i in M.MOUTH]),
            "pose": M.head_pose(*[pts[i] for i in M.POSE_POINTS]),
        }

    def _process_mediapipe(self, frame, now):
        h, w = frame.shape[:2]
        det_img, brightness, low_light = self._prepare(frame)
        rgb = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)   # OpenCV is BGR, MediaPipe wants RGB
        rgb.flags.writeable = False                      # lets MediaPipe skip a copy
        results = self.face_mesh.process(rgb)

        notes = []
        if low_light:
            notes.append("Low light - image enhanced, accuracy reduced")
        if results.multi_face_landmarks:
            m = self._measure(results.multi_face_landmarks[0].landmark, w, h)
            pose = m["pose"]
            info = self.engine.update(now, True, ear=m["ear"], mar=m["mar"],
                                      pitch=pose[0] if pose else None,
                                      yaw=pose[1] if pose else None)
            if m["asym"]:
                notes.append("One eye unclear (glare/occlusion?) - using the more open eye")
            self._draw_landmarks(frame, m["pts"])
        else:
            info = self.engine.update(now, False)
        return self._finish(frame, info, notes, brightness, "mediapipe")

    # ---------------------------------------------------------- Haar backend
    def _load_haar(self):
        # OpenCV 5 builds may not ship Haar cascades at all -> fail with a clear message.
        base = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if not hasattr(cv2, "CascadeClassifier") or not base:
            raise RuntimeError("Neither MediaPipe Face Mesh nor OpenCV Haar cascades are "
                               "available. Run: pip install mediapipe==0.10.14")
        self.face_cascade = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
        if self.face_cascade.empty() or self.eye_cascade.empty():
            raise RuntimeError("Could not load OpenCV Haar cascade files.")

    def _haar_detect(self, frame):
        """Returns (face_found, number_of_eyes_found); draws boxes on the frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            return False, 0
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])      # largest face = driver
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
        roi = gray[y:y + int(fh * 0.6), x:x + fw]                  # eyes live in the upper face
        eyes = self.eye_cascade.detectMultiScale(roi)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (0, 255, 180), 2)
        return True, len(eyes)

    def _process_haar(self, frame, now):
        brightness = M.mean_brightness(frame)
        found, eyes = self._haar_detect(frame)
        if found:
            info = self.engine.update(now, True, eyes_closed=(eyes < 2))
        else:
            info = self.engine.update(now, False)
        notes = ["Fallback mode: Haar cascades (no EAR / yawn / head pose)"]
        if brightness < self.cfg.low_light_brightness:
            notes.append("Low light - detection less reliable")
        return self._finish(frame, info, notes, brightness, "haar")

    # --------------------------------------------------------- single image
    def analyze_image(self, frame):
        """
        Stateless analysis of ONE photo (the Test Image tab). Uses its own
        FaceMesh so it can never disturb the live session, and is thread-safe.
        """
        h, w = frame.shape[:2]
        det_img, brightness, low_light = self._prepare(frame)
        notes = ["Single image: default EAR threshold; real drowsiness needs a video sequence"]
        if low_light:
            notes.append("Low light - image enhanced, accuracy reduced")
        out = {"found": False, "ear": 0.0, "mar": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        closed = False

        if self.use_mediapipe:
            rgb = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
            with self._static_lock:
                if self._static_mesh is None:
                    self._static_mesh = mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=True, max_num_faces=1,
                        refine_landmarks=True, min_detection_confidence=0.5)
                results = self._static_mesh.process(rgb)
            if results.multi_face_landmarks:
                m = self._measure(results.multi_face_landmarks[0].landmark, w, h)
                out.update(found=True, ear=m["ear"], mar=m["mar"])
                if m["pose"]:
                    out["pitch"], out["yaw"], out["roll"] = m["pose"]
                closed = m["ear"] < self.cfg.default_ear_threshold
                if m["mar"] >= self.cfg.mar_yawn_threshold:
                    notes.append("Mouth wide open (possible yawn)")
                if m["asym"]:
                    notes.append("One eye unclear (glare/occlusion?)")
                self._draw_landmarks(frame, m["pts"])
        else:
            found, eyes = self._haar_detect(frame)
            out["found"] = found
            closed = found and eyes < 2

        status = "No Face" if not out["found"] else ("Eyes Closed" if closed else "Eyes Open")
        info = {"status": status, "ear": out["ear"], "mar": out["mar"],
                "risk_score": None, "risk_level": 0, "reasons": [], "calibrating": False}
        self._draw_overlay(frame, info)
        out.update(frame=frame, status=status, notes=notes)
        return out

    # ---------------------------------------------------------------- drawing
    def _finish(self, frame, info, notes, brightness, backend):
        self._draw_overlay(frame, info)
        result = dict(info)
        result.update(frame=frame, notes=notes, brightness=round(brightness, 1), backend=backend)
        return result

    @staticmethod
    def _draw_landmarks(frame, pts):
        for idx in M.LEFT_EYE + M.RIGHT_EYE:
            cv2.circle(frame, (int(pts[idx][0]), int(pts[idx][1])), 2, (0, 255, 180), -1)
        for idx in M.MOUTH:
            cv2.circle(frame, (int(pts[idx][0]), int(pts[idx][1])), 2, (255, 200, 0), -1)

    @staticmethod
    def _draw_overlay(frame, info):
        h, w = frame.shape[:2]
        status = info["status"]
        color = STATUS_COLORS.get(status, (110, 110, 110))

        # top banner: status + EAR / MAR
        cv2.rectangle(frame, (0, 0), (w, 44), color, -1)
        cv2.putText(frame, f"STATUS: {status}", (10, 31), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"EAR {info['ear']:.2f}  MAR {info['mar']:.2f}", (w - 230, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # first reason / calibration hint under the banner
        if info.get("calibrating"):
            pct = int(info.get("calibration_progress", 0) * 100)
            _text(frame, f"Calibrating {pct}% - look straight ahead, eyes open", (10, 68), 0.6)
        elif info.get("reasons"):
            _text(frame, info["reasons"][0], (10, 68), 0.6, (0, 215, 255))

        # bottom-left risk bar
        score = info.get("risk_score")
        if score is not None and not info.get("calibrating"):
            bar_color = (0, 200, 80) if info["risk_level"] == 0 else \
                (0, 170, 255) if info["risk_level"] == 1 else (0, 60, 255)
            cv2.rectangle(frame, (10, h - 26), (210, h - 12), (60, 60, 60), -1)
            cv2.rectangle(frame, (10, h - 26), (10 + 2 * int(score), h - 12), bar_color, -1)
            _text(frame, f"RISK {score}%", (218, h - 13), 0.5)

        # critical: red border + big message
        if info.get("risk_level") == 2:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 10)
            msg = CRITICAL_TEXT.get(status, "ALERT!")
            (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
            _text(frame, msg, ((w - tw) // 2, h - 60), 1.6, (0, 60, 255), 4)   # low on the frame: keeps the face visible
