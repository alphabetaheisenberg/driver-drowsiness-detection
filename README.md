# 👁 DrowseGuard — Driver Drowsiness Detection System

> A real-time computer-vision system that watches a driver's face through a webcam and raises an alert when it sees the signs of fatigue — **long eye closure, high PERCLOS, yawning, head nodding / looking away, or the driver disappearing from view** — fused into a single risk level.

![Python](https://img.shields.io/badge/Python-3.8--3.11-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=flat-square)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-orange?style=flat-square)
![Tests](https://img.shields.io/badge/unit%20tests-37%20passing-brightgreen?style=flat-square)

---

## 🧠 Problem

Drowsy driving is a silent killer: unlike drunk driving there is no obvious external sign, and a driver who is fatigued often cannot judge it themselves. DrowseGuard monitors the driver continuously and warns **before** a micro-sleep turns into an accident.

> ⚠️ **Prototype notice.** DrowseGuard is a driver-*assist* research prototype built on a standard webcam. It has not been validated on a labelled dataset or certified as a safety device.

---

## ✨ What's new in v2

| Limitation in v1 | Fix in v2 |
|---|---|
| Thresholds counted **frames** (20 frames = different time on every PC) | Everything is **time-based** (seconds) — identical behaviour at 15 or 30 FPS |
| One noisy frame reset the closure counter | **Debounced** closure timer + smoothed EAR |
| Fixed EAR threshold (0.25) for everyone | **Per-driver calibration** (threshold = 75 % of your own open-eye EAR) |
| Blink logic could not tell blink from drowsiness well | Blinks vs long closures by duration, **blink rate**, and **PERCLOS** over 60 s |
| Eyes only | **Yawn detection** (Mouth Aspect Ratio) |
| Looking down / head turned caused false alarms; nodding off was invisible | **Head pose** (pitch / yaw / roll, relative to your neutral pose). Eye logic is paused when the head is turned away; head-down / looking-away has its own alert |
| "No Face" was silent | Escalates to WARNING (2 s) and CRITICAL (5 s) |
| One signal decided everything | **Risk fusion** → NORMAL / WARNING / CRITICAL with human-readable reasons |
| Visual alert only | **Audio alarm** in the dashboard (browser sound) and `--alarm` in the CLI |
| Low light broke detection | Automatic **CLAHE contrast enhancement** + a visible low-light notice |
| One occluded eye (glare, hand) caused false alerts | Uses the **more-open eye** when the two eyes disagree strongly |
| Each browser tab opened its own camera; stats only updated while watching | **One background camera thread**; many clients share the latest frame |
| Photo upload changed the live session state; bad files crashed it | Upload is **stateless**, thread-safe, validated, size-limited |
| Event log guessed from polling | **Server-side event log** (never misses an event) |
| Broken MediaPipe installs crashed at start-up | Detects the missing `mp.solutions` API and falls back to Haar cascades |

---

## 🛠️ Tech Stack

**Python 3.10** · **MediaPipe Face Mesh** (468 3-D landmarks) · **OpenCV** · **NumPy** · **Flask** (REST API + MJPEG stream) · vanilla JS dashboard (Web Audio for the alarm) · `unittest`

---

## 📁 Project Structure

```
drowsiness-detection/
├── app.py                  # Flask web app (routes, API)
├── cli.py                  # command-line mode (webcam / video file / headless)
├── requirements.txt
├── README.md   LICENSE   .gitignore
│
├── utils/
│   ├── config.py           # every tunable threshold in one place
│   ├── metrics.py          # EAR, MAR, head pose, low-light helpers (pure geometry)
│   ├── engine.py           # FatigueEngine: calibration, timers, PERCLOS, risk fusion
│   ├── detector.py         # MediaPipe + HUD overlay + Haar fallback
│   └── camera.py           # background camera thread
│
├── templates/
│   └── index.html          # dashboard
│
└── tests/
    ├── test_metrics.py     # geometry tests
    └── test_engine.py      # fatigue-engine tests on a simulated timeline
```

---

## ⚙️ Setup

```bash
git clone https://github.com/alphabetaheisenberg/driver-drowsiness-detection.git
cd driver-drowsiness-detection

python -m venv venv
venv\Scripts\activate          # Windows   (Linux/macOS: source venv/bin/activate)

pip install -r requirements.txt
```

Requires Python **3.8 – 3.11** (MediaPipe's supported range) and a webcam.

> **Why `mediapipe==0.10.14`?** Newer MediaPipe builds removed/broke the legacy `mp.solutions` API this project uses (`AttributeError: module 'mediapipe' has no attribute 'solutions'`). Pinning keeps the install reproducible.

---

## 🚀 Run

### Web dashboard
```bash
python app.py                  # http://127.0.0.1:5000
python app.py --camera 1       # use a different camera
python app.py --debug          # Flask debug mode
```
1. **Calibration (first ~5 s):** look straight ahead with your eyes open. The system learns *your* open-eye EAR and neutral head pose.
2. Click **Sound off → Sound on** once to enable the alarm (browsers require a click).
3. **Recalibrate** if you change seat position; **Reset** starts a fresh session.

### Command line
```bash
python cli.py                                  # webcam
python cli.py --source drive.mp4               # video file
python cli.py --source drive.mp4 --output annotated.mp4 --no-display
python cli.py --alarm                          # beep on every CRITICAL alert
```
For video files the engine uses **video time**, so results are correct even when processing faster than real time.

### Tests
```bash
python -m unittest discover -s tests -t .
```

---

## 🔬 How it works

```
Camera frame ──► (CLAHE if dark) ──► MediaPipe Face Mesh (468 3-D landmarks)
                                          │
                  ┌───────────────────────┼────────────────────────┐
                  ▼                       ▼                        ▼
            EAR (both eyes)        MAR (inner lips)        Head pose (3-D landmarks)
                  └───────────────────────┼────────────────────────┘
                                          ▼
                                   FatigueEngine
        calibration · debounced eye-closure timer · blinks · PERCLOS
        yawn timer · head-away timer · face-lost timer
                                          ▼
                       risk score 0-100 %  →  NORMAL / WARNING / CRITICAL
                                          ▼
                      HUD overlay · dashboard · event log · alarm
```

**Eye Aspect Ratio** — `EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2·‖p1−p4‖)`. It is a ratio, so it is independent of distance to the camera. When the eye closes the numerator collapses while the eye width barely changes.

**Mouth Aspect Ratio** — three vertical inner-lip gaps over the mouth width. A yawn is MAR ≥ 0.6 sustained for 1.2 s (talking stays well below).

**Head pose** — the face's own coordinate frame is built from the eye corners, forehead and chin 3-D landmarks; pitch/yaw/roll come from where that frame points. Angles are measured **relative to the neutral pose captured during calibration**, so a camera mounted high, low or off-centre does not cause false alarms.

**PERCLOS** — the fraction of the last 60 s during which the eyes were mostly closed (EAR < 50 % of the driver's open-eye EAR). Only frames with a reliable (frontal) head pose are counted.

**Risk fusion** — each signal is scaled so that its *warning* level maps to 0.5 and its *critical* level to 1.0. The final score is `min(1, strongest + 0.5 × second strongest)`, so two moderate signals (e.g. a yawn plus 0.75 s eye closure) together reach CRITICAL while either alone is only a warning.

| Signal | WARNING | CRITICAL |
|---|---|---|
| Continuous eye closure | ≥ 0.5 s | ≥ 0.8 s |
| PERCLOS (60 s window) | ≥ 15 % | ≥ 25 % |
| Head down / up / looking away | ≥ 0.8 s | ≥ 1.5 s |
| Face not visible | ≥ 2 s | ≥ 5 s |
| Yawns | yawning now or ≥ 2 in 10 min | — (only in combination) |

All values live in [`utils/config.py`](utils/config.py).

---

## 🌐 API

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | dashboard |
| `/video_feed` | GET | MJPEG stream of annotated frames |
| `/stats?since=<id>` | GET | live metrics, risk level, new events |
| `/calibrate` | POST | re-run calibration |
| `/reset` | POST | new session (keeps calibration) |
| `/upload` | POST | analyse one photo (stateless) |
| `/health` | GET | camera / backend status |

---

## ⚠️ Known limitations (honest list)

- **Sunglasses / very dark scenes** cannot be solved in software with an RGB webcam — production driver-monitoring systems use **infrared cameras**.
- A **face mask** hides the mouth; MediaPipe still "guesses" lip landmarks, so yawn detection is unreliable then.
- Head pose from MediaPipe's predicted depth is **approximate (a few degrees)**; it is used relative to the calibrated neutral pose for that reason.
- Thresholds come from the literature and reasoning, **not from a labelled-dataset evaluation** (future work: benchmark on NTHU-DDD / YawDD and tune with ROC curves).
- Single driver, single camera; no vehicle signals (steering, lane position).
- Not a certified safety device.

## 🗺️ Future work
Dataset benchmarking · infrared camera support · steering/lane-signal fusion · phone-use detection · a lightweight learned classifier on the engine's features · mobile app.

---

## 📄 License
MIT — see [LICENSE](LICENSE).

*Built as a BYOP capstone for a Computer Vision course, motivated by India's road-safety crisis.*
