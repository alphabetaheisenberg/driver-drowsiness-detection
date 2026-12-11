"""
app.py - Flask web app for DrowseGuard.

Routes
    /             dashboard
    /video_feed   MJPEG stream of the annotated camera frames
    /stats        JSON: live metrics, risk level, new events (poll ?since=<id>)
    /reset        POST: new session (keeps calibration)
    /calibrate    POST: recalibrate to the current driver
    /upload       POST: analyse one photo (stateless)
    /health       JSON: is the camera alive?
"""
import argparse
import atexit
import base64
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from utils.camera import CameraWorker
from utils.detector import DrowsinessDetector, MEDIAPIPE_AVAILABLE

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # reject uploads > 10 MB

CAMERA_INDEX = int(os.environ.get("DROWSEGUARD_CAMERA", "0"))

_detector = None
_worker = None
_lock = threading.Lock()


def get_worker():
    """Create the detector + camera thread on first use (safe with Flask's reloader)."""
    global _detector, _worker
    with _lock:
        if _worker is None:
            _detector = DrowsinessDetector()
            _worker = CameraWorker(_detector, source=CAMERA_INDEX)
            atexit.register(_worker.stop)
        _worker.start()
        return _worker


def get_detector():
    get_worker()
    return _detector


def _fmt_duration(seconds):
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours}:{mins:02d}:{secs:02d}" if hours else f"{mins:02d}:{secs:02d}"


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Image too large (max 10 MB)"}), 413


@app.route("/")
def index():
    get_worker()          # warm the camera up while the page loads
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    worker = get_worker()

    def stream():
        last = -1
        while True:
            jpeg, last = worker.wait_for_frame(last)
            if jpeg is None:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")

    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    worker = get_worker()
    detector = get_detector()
    since = request.args.get("since", 0, type=int)
    data = worker.get_stats()
    data["session_time"] = _fmt_duration(detector.engine.session_elapsed(time.monotonic()))
    data["events"] = detector.engine.events_since(since)
    data["last_event_id"] = detector.engine.last_event_id
    data["mediapipe"] = MEDIAPIPE_AVAILABLE
    if "status" not in data:                      # camera not producing frames yet
        data.update(status="Starting", risk_level=0, risk_label="NORMAL", risk_score=0,
                    calibrating=False, calibration_progress=0.0, ear=0.0, ear_threshold=0.25,
                    mar=0.0, pitch=0.0, yaw=0.0, perclos=0.0, blinks=0, yawns=0, alerts=0,
                    reasons=[], notes=[])
    return jsonify(data)


@app.route("/reset", methods=["POST"])
def reset():
    get_detector().reset(keep_calibration=True)
    return jsonify({"success": True})


@app.route("/calibrate", methods=["POST"])
def calibrate():
    get_detector().recalibrate()
    return jsonify({"success": True})


@app.route("/health")
def health():
    worker = get_worker()
    return jsonify({"ok": worker.error is None, "camera_error": worker.error,
                    "mediapipe": MEDIAPIPE_AVAILABLE})


@app.route("/upload", methods=["POST"])
def upload():
    """Analyse one uploaded photo. Stateless - never touches the live session."""
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400
    frame = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not read that file as an image"}), 400

    result = get_detector().analyze_image(frame)
    ok, buf = cv2.imencode(".jpg", result["frame"])
    encoded = base64.b64encode(buf).decode("utf-8")
    return jsonify({
        "image": f"data:image/jpeg;base64,{encoded}",
        "status": result["status"],
        "ear": round(result["ear"], 3),
        "mar": round(result["mar"], 3),
        "pitch": round(result["pitch"], 1),
        "yaw": round(result["yaw"], 1),
        "notes": result["notes"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DrowseGuard web dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="camera index (default 0)")
    parser.add_argument("--debug", action="store_true", help="Flask debug mode (auto-reload)")
    args, _ = parser.parse_known_args()
    CAMERA_INDEX = args.camera
    # use_reloader=False: the reloader would start a 2nd process fighting for the webcam
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False, threaded=True)
