# 👁 DrowseGuard — Driver Drowsiness Detection System

> A real-time computer vision system that monitors drivers for signs of drowsiness using facial landmark analysis and Eye Aspect Ratio (EAR) computation — before fatigue turns fatal.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-2.3%2B-lightgrey?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=flat-square)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange?style=flat-square)

---

## 🧠 Problem Statement

Drowsy driving is one of the leading causes of road fatalities worldwide. In India alone, fatigue-related accidents account for thousands of deaths annually. Unlike drunk driving, drowsiness is silent and hard to self-detect.

**DrowseGuard** uses computer vision to continuously monitor a driver's eyes in real time and raises an alert the moment signs of drowsiness are detected — giving drivers time to pull over safely.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 **Real-time webcam monitoring** | Continuous live feed with overlay annotations |
| 📐 **EAR-based detection** | Eye Aspect Ratio computed from 12 facial landmarks |
| ⚠️ **Drowsiness alerts** | Visual + on-screen warning when eyes close for 20+ frames |
| 🖼️ **Image upload testing** | Test detection on a static photo via the web UI |
| 💻 **CLI mode** | Run headlessly on video files from the command line |
| 📊 **Session statistics** | Blink count, alert count, session timer, EAR gauge |
| 🔄 **Fallback mode** | Uses OpenCV Haar cascades if MediaPipe is unavailable |

---

## 🛠️ Tech Stack

- **Python 3.10**
- **MediaPipe** — Face Mesh for 468-point facial landmark detection
- **OpenCV** — Frame capture, annotation, Haar cascade fallback
- **Flask** — Lightweight web server & REST API
- **NumPy** — EAR computation via Euclidean distance

---

## 📁 Project Structure
drowsiness-detection/
│
├── app.py                  # Flask web application (main entry point)
├── cli.py                  # Command-line interface for video/webcam
├── requirements.txt        # Python dependencies
│
├── utils/
│   ├── init.py
│   └── detector.py         # Core DrowsinessDetector class (EAR logic)
│
└── templates/
└── index.html          # Web UI (dark dashboard)

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8–3.11 (MediaPipe compatibility range)
- A working webcam (for live mode)
- pip

### Step 1 — Clone the repository

```bash
git clone https://github.com/alphabetaheisenberg/drowsiness-detection.git
cd drowsiness-detection
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# On Linux/macOS:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** If MediaPipe fails to import with `AttributeError: module 'mediapipe' has no attribute 'solutions'`, this is a known issue with newer MediaPipe releases removing the legacy Solutions API. This project pins `mediapipe==0.10.14`, a stable version confirmed to work.

---

## 🚀 Running the Project

### Option A — Web App (Recommended)

```bash
python app.py
```

Then open your browser at: **http://localhost:5000**

> **Note for WSL / VM users:** If `http://localhost:5000` doesn't open,
> run `python app.py --host 0.0.0.0` instead and visit `http://127.0.0.1:5000`

You will see:
- Live webcam feed with facial landmark overlay
- Real-time EAR gauge and status
- Event log (blinks, drowsy events)
- Upload tab to test on a static image

### Option B — Command Line Interface

```bash
# Use default webcam
python cli.py

# Use a specific video file
python cli.py --source path/to/video.mp4

# Save annotated output
python cli.py --source path/to/video.mp4 --output result.mp4

# Run headless (no display window, prints stats to terminal)
python cli.py --no-display
```

---

## 🔬 How It Works

### Eye Aspect Ratio (EAR)

EAR is a scalar that measures how open the eye is, computed from 6 landmarks per eye:
    EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 × ‖p1−p4‖)

Where p1–p6 are the six eye landmark coordinates.

- **EAR ≈ 0.3+** → Eye is open (Awake)
- **EAR < 0.25** → Eye is closing (potential drowsiness)
- **EAR < 0.25 for 20+ consecutive frames** → **DROWSY — Alert triggered**

### Pipeline
Webcam Frame
│
▼
MediaPipe Face Mesh (468 landmarks)
│
▼
Extract 6 left-eye + 6 right-eye landmarks
│
▼
Compute EAR for each eye → Average
│
▼
EAR < 0.25? → Increment counter
│
Counter ≥ 20? → DROWSY STATUS → Alert

---

## 📸 Screenshots

> Run the app and visit `http://localhost:5000` to see the live dashboard.

The UI includes:
- Dark HUD-style camera feed with corner frame decorations
- Real-time EAR bar gauge with threshold marker
- Session stats: blinks, alerts, session time
- Color-coded status chip (green = Awake, red = Drowsy)
- Event log with timestamps

---

## 🎓 Course Concepts Covered

| Concept | Application |
|---|---|
| Face Detection | MediaPipe Face Mesh / OpenCV Haar Cascade |
| Facial Landmark Detection | 468-point mesh, 12 eye landmarks |
| Image Processing | Frame capture, BGR→RGB conversion, annotation |
| CNNs (underlying MediaPipe) | Deep learning backbone for landmark prediction |
| Object Detection (fallback) | Haar cascade eye detection |
| Real-time Video Processing | OpenCV VideoCapture stream loop |

---

## ⚠️ Known Limitations

- Performance depends on lighting conditions — ensure good frontal lighting
- Strong glasses/sunglasses may affect landmark detection accuracy
- The EAR threshold (0.25) may need tuning for different individuals
- MediaPipe requires Python 3.8–3.11; use the fallback mode for Python 3.12+

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built as a BYOP capstone project for a Computer Vision course. Problem motivated by India's road safety crisis.*