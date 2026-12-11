"""
cli.py - run DrowseGuard on a webcam or a video file from the command line.

Usage:
    python cli.py                              # default webcam
    python cli.py --source path/to/video.mp4   # video file
    python cli.py --no-display                 # headless, prints stats only
    python cli.py --source in.mp4 --output out.mp4
    python cli.py --alarm                      # beep on every CRITICAL alert
"""
import argparse
import sys
import threading
import time

import cv2

from utils.detector import DrowsinessDetector


def beep():
    """Non-blocking alarm: winsound on Windows, terminal bell elsewhere."""
    def _play():
        try:
            import winsound
            winsound.Beep(1000, 300)
        except ImportError:
            print("\a", end="", flush=True)
    threading.Thread(target=_play, daemon=True).start()


def run(source, display=True, output=None, alarm=False):
    is_file = not source.isdigit()
    cap = cv2.VideoCapture(source if is_file else int(source))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = DrowsinessDetector()
    writer = None
    if output:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
        print(f"[INFO] Saving annotated video to: {output}")

    print("[INFO] Starting detection. Press 'q' in the window (or Ctrl+C) to quit.")
    print("[INFO] First ~5 s = calibration: look straight ahead with eyes open.")
    frame_count, result, last_alerts = 0, None, 0
    start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[INFO] End of stream.")
                break
            # For files use VIDEO time so time-based rules work at any processing speed.
            ts = frame_count / video_fps if is_file else None
            result = detector.process_frame(frame, timestamp=ts)
            frame_count += 1

            if alarm and result["alerts"] > last_alerts:
                beep()
            last_alerts = result["alerts"]

            if frame_count % 30 == 0:
                elapsed = time.time() - start
                print(f"[{elapsed:5.1f}s] {result['status']:11s} | risk {result['risk_score']:3d}% | "
                      f"EAR {result['ear']:.3f} | MAR {result['mar']:.2f} | PERCLOS {result['perclos']*100:3.0f}% | "
                      f"blinks {result['blinks']} | yawns {result['yawns']} | alerts {result['alerts']} | "
                      f"{frame_count / elapsed:4.1f} FPS")
            if writer:
                writer.write(result["frame"])
            if display:
                cv2.imshow("DrowseGuard - press Q to quit", result["frame"])
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] User quit.")
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        detector.close()

    elapsed = max(time.time() - start, 1e-9)
    print(f"\n[SUMMARY] {frame_count} frames in {elapsed:.1f}s ({frame_count / elapsed:.1f} FPS)")
    if result:
        print(f"[SUMMARY] Blinks: {result['blinks']} | Yawns: {result['yawns']} | "
              f"Alerts: {result['alerts']} | Final status: {result['status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DrowseGuard - driver drowsiness detection CLI")
    parser.add_argument("--source", default="0", help="'0' for webcam or a video file path")
    parser.add_argument("--no-display", action="store_true", help="headless (no window)")
    parser.add_argument("--output", default=None, help="save annotated video, e.g. output.mp4")
    parser.add_argument("--alarm", action="store_true", help="beep when a CRITICAL alert starts")
    args = parser.parse_args()
    run(args.source, display=not args.no_display, output=args.output, alarm=args.alarm)
