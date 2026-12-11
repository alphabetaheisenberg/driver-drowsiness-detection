"""
camera.py - one background thread owns the webcam.

Old design: every browser tab that opened /video_feed opened its own camera and
the stats only changed while somebody was watching. New design: a single
CameraWorker reads frames, runs detection, and publishes the newest JPEG and
stats; any number of clients just read the latest result.
"""
import os
import threading
import time

import cv2
import numpy as np


class CameraWorker:
    def __init__(self, detector, source=0, width=640, height=480, jpeg_quality=80):
        self.detector = detector
        self.source = source
        self.width, self.height = width, height
        self.jpeg_quality = jpeg_quality
        self.error = None

        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self._jpeg = None
        self._frame_id = 0
        self._stats = {}
        self._fps = 0.0

    # -------------------------------------------------------------- lifecycle
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera-worker")
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=3)

    # ----------------------------------------------------------------- reading
    def wait_for_frame(self, last_id, timeout=2.0):
        """Block until a frame newer than `last_id` exists. Returns (jpeg, id)."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id != last_id or self._stop.is_set(), timeout)
            return self._jpeg, self._frame_id

    def get_stats(self):
        with self._cond:
            stats = dict(self._stats)
        stats["camera_error"] = self.error
        return stats

    # ---------------------------------------------------------------- internals
    def _open(self):
        backend = cv2.CAP_DSHOW if (os.name == "nt" and isinstance(self.source, int)) else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.source, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # keep only the newest frame -> lower latency
        return cap

    def _publish(self, jpeg, stats=None):
        with self._cond:
            self._jpeg = jpeg
            self._frame_id += 1
            if stats is not None:
                self._stats = stats
            self._cond.notify_all()

    def _placeholder(self, message):
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cv2.putText(img, "CAMERA UNAVAILABLE", (self.width // 2 - 190, self.height // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 60, 255), 2, cv2.LINE_AA)
        cv2.putText(img, message[:60], (20, self.height // 2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes() if ok else None

    def _loop(self):
        cap = None
        last_loop = None
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        while not self._stop.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    self.error = "Camera not available - close other apps using it, then wait"
                    self._publish(self._placeholder(self.error))
                    self._stop.wait(2.0)
                    continue
                self.error = None

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                cap = None
                self.error = "Camera read failed - reconnecting"
                self._stop.wait(1.0)
                continue

            t0 = time.perf_counter()
            result = self.detector.process_frame(frame)
            annotated = result.pop("frame")
            ok, buf = cv2.imencode(".jpg", annotated, encode_params)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            now = time.perf_counter()
            if last_loop is not None and now > last_loop:
                inst = 1.0 / (now - last_loop)
                self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst  # smoothed
            last_loop = now

            result["fps"] = round(self._fps, 1)
            result["latency_ms"] = round(latency_ms, 1)
            if ok:
                self._publish(buf.tobytes(), result)

        if cap is not None:
            cap.release()
