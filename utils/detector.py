import cv2
import numpy as np
import time

try:
    import mediapipe as mp # type: ignore
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

# Eye Aspect Ratio threshold — below this = eye is closing
EAR_THRESHOLD = 0.25
# Consecutive frames below threshold to trigger drowsiness
EAR_CONSEC_FRAMES = 20
# Blink threshold (short eye closure)
BLINK_FRAMES = 3

# MediaPipe face mesh landmark indices for eyes
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    """Calculate Eye Aspect Ratio (EAR) from landmark coordinates."""
    coords = []
    for idx in eye_indices:
        lm = landmarks[idx]
        coords.append((lm.x * img_w, lm.y * img_h))

    # Vertical distances
    A = np.linalg.norm(np.array(coords[1]) - np.array(coords[5]))
    B = np.linalg.norm(np.array(coords[2]) - np.array(coords[4]))
    # Horizontal distance
    C = np.linalg.norm(np.array(coords[0]) - np.array(coords[3]))

    ear = (A + B) / (2.0 * C)
    return ear


class DrowsinessDetector:
    def __init__(self):
        self.counter = 0
        self.blink_counter = 0
        self.blinks = 0
        self.status = "Awake"
        self.ear = 0.3
        self.alert_start = None

        if MEDIAPIPE_AVAILABLE:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_draw = mp.solutions.drawing_utils
            self.mp_styles = mp.solutions.drawing_styles
        else:
            # Fallback: use OpenCV Haar cascade
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml')

    def reset(self):
        self.counter = 0
        self.blink_counter = 0
        self.blinks = 0
        self.status = "Awake"

    def _draw_overlay(self, frame, status, ear):
        """Draw HUD overlay on frame."""
        h, w = frame.shape[:2]

        # Status banner
        color = (0, 200, 80) if status == "Awake" else (0, 60, 255)
        cv2.rectangle(frame, (0, 0), (w, 50), color, -1)
        cv2.putText(frame, f"STATUS: {status}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        # EAR display
        cv2.putText(frame, f"EAR: {ear:.3f}", (w - 160, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # EAR threshold line indicator
        bar_x, bar_y = 10, h - 20
        bar_w = int(ear * 500)
        cv2.rectangle(frame, (bar_x, bar_y - 10), (bar_x + 200, bar_y + 5), (60, 60, 60), -1)
        bar_color = (0, 200, 80) if ear > EAR_THRESHOLD else (0, 60, 255)
        cv2.rectangle(frame, (bar_x, bar_y - 10),
                      (bar_x + min(bar_w, 200), bar_y + 5), bar_color, -1)
        cv2.putText(frame, "EAR", (bar_x + 205, bar_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # DROWSY warning flash
        if status == "DROWSY":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 200), -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.putText(frame, "WAKE UP!", (w // 2 - 120, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 60, 255), 3)

        return frame

    def process_frame_mediapipe(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            lms = face_landmarks.landmark

            left_ear = eye_aspect_ratio(lms, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(lms, RIGHT_EYE, w, h)
            self.ear = (left_ear + right_ear) / 2.0

            # Draw eye contours
            for idx in LEFT_EYE + RIGHT_EYE:
                x = int(lms[idx].x * w)
                y = int(lms[idx].y * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 180), -1)

            # Drowsiness logic
            if self.ear < EAR_THRESHOLD:
                self.counter += 1
                if self.counter >= EAR_CONSEC_FRAMES:
                    self.status = "DROWSY"
                elif self.counter >= BLINK_FRAMES:
                    self.blink_counter += 1
                    if self.blink_counter == 1:
                        self.blinks += 1
            else:
                if self.counter >= BLINK_FRAMES and self.counter < EAR_CONSEC_FRAMES:
                    pass  # blink already counted
                self.counter = 0
                self.blink_counter = 0
                if self.status == "DROWSY":
                    self.status = "Awake"
        else:
            self.ear = 0.0
            self.status = "No Face"

        frame = self._draw_overlay(frame, self.status, self.ear)
        return {"frame": frame, "status": self.status, "ear": self.ear, "blinks": self.blinks}

    def process_frame_opencv(self, frame):
        """Fallback detector using Haar cascades (no EAR, basic eye open/closed)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        eyes_detected = 0
        for (x, y, fw, fh) in faces:
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
            roi_gray = gray[y:y + fh, x:x + fw]
            eyes = self.eye_cascade.detectMultiScale(roi_gray)
            eyes_detected = len(eyes)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(frame, (x + ex, y + ey),
                              (x + ex + ew, y + ey + eh), (0, 255, 180), 2)

        if len(faces) == 0:
            self.status = "No Face"
            self.ear = 0.0
        elif eyes_detected < 2:
            self.counter += 1
            if self.counter >= EAR_CONSEC_FRAMES:
                self.status = "DROWSY"
        else:
            self.counter = 0
            self.status = "Awake"
            self.ear = 0.3  # dummy value for display

        frame = self._draw_overlay(frame, self.status, self.ear)
        return {"frame": frame, "status": self.status, "ear": self.ear, "blinks": self.blinks}

    def process_frame(self, frame):
        if MEDIAPIPE_AVAILABLE:
            return self.process_frame_mediapipe(frame)
        else:
            return self.process_frame_opencv(frame)