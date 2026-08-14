# ✋ GestureControl

> Control your Windows PC with hand gestures — no extra hardware required.

GestureControl is a real-time hand-gesture recognition application built with **Python**, **MediaPipe**, and **OpenCV**. It watches your webcam, detects 11 distinct hand gestures, and maps them to system actions such as taking screenshots, controlling volume, navigating slides, and toggling mute — all through a polished dark-themed **Tkinter** GUI.

---

## ✨ Features

- 🖐 **11 supported gestures** — classified in real time using MediaPipe's Hand Landmarker model
- ⚡ **Instant system actions** — volume control, screenshots, keyboard shortcuts, mute toggle
- 🎯 **Anti-flicker smoothing** — gestures must be held for a configurable number of frames before triggering
- 🖥 **Dark-themed GUI** — live camera feed with landmark overlay, stability progress bar, and a timestamped action log
- ⚙️ **Settings dialog** — configure camera index, detection confidence, and smoothing frame count at runtime
- 🔒 **Graceful fallbacks** — works even if optional dependencies (`pycaw`, `pyautogui`) are missing
- 🔄 **Thread-safe design** — OpenCV runs in a background thread; the GUI never freezes

---

## 🤌 Gesture Reference

| Gesture | Emoji | Action |
|---|---|---|
| Open Palm | ✋ | Stop (logged) |
| Fist | ✊ | Pause (logged) |
| Thumbs Up | 👍 | Confirm (logged) |
| Thumbs Down | 👎 | Dislike (logged) |
| Peace Sign | ✌️ | **Screenshot** |
| Index Up | ☝️ | **Next** (→ arrow key) |
| Three Fingers | 🤟 | **Previous** (← arrow key) |
| OK Sign | 👌 | Select (logged) |
| Call Me | 🤙 | **Mute toggle** |
| Rock / Spread | 🖖 | **Volume Up** |
| Pinch | 🤌 | Zoom (logged) |

---

## 🗂 Project Structure

```
gesture_control/
├── main.py                  # Entry point — launches the Tkinter GUI
├── hand_tracker.py          # MediaPipe Hand Landmarker wrapper (Tasks API v1.0+)
├── gesture_classifier.py    # Landmark-to-gesture classification + temporal smoothing
├── actions.py               # Gesture → system action dispatcher
├── hand_landmarker.task     # Pre-bundled MediaPipe model (~7.5 MB)
├── requirements.txt         # Python dependencies
└── ui/
    └── app_window.py        # Dark-themed Tkinter GUI (camera feed + sidebar)
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10+**
- A working **webcam**
- Windows (volume control via `pycaw`; other actions work cross-platform)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/gesture_control.git
cd gesture_control

# 2. (Recommended) Create a virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

The app will open a **1160 × 580** window. Click **▶ Start Camera** to begin gesture detection.

> **Note:** The MediaPipe model (`hand_landmarker.task`) is already bundled in the repo. If it is missing, it will be downloaded automatically (~7.5 MB) on first launch.

---

## ⚙️ Configuration

Click the **⚙ Settings** button in the GUI to adjust:

| Setting | Default | Description |
|---|---|---|
| Camera index | `0` | Which webcam to use (`0` = default) |
| Detection confidence | `0.70` | Minimum confidence for hand detection |
| Smoothing frames | `10` | Frames a gesture must be held to trigger |

---

## 🛠 Architecture

```
Webcam (OpenCV)
    │
    ▼
HandTracker          ← MediaPipe Tasks API wrapper
    │ landmarks
    ▼
GestureClassifier    ← Geometry-based rules + temporal buffer
    │ confirmed gesture
    ▼
ActionDispatcher     ← Maps gesture → system action (pyautogui / pycaw)
    │ result log entry
    ▼
AppWindow (Tkinter)  ← Thread-safe GUI updates via .after()
```

- **`HandTracker`** converts raw BGR frames to MediaPipe inference results and exposes 3-D joint-angle-based finger state extraction — more reliable than simple Y-coordinate comparisons when the hand is tilted.
- **`GestureClassifier`** applies rule-based geometry (joint angles, pinch ratios normalised to palm width) and wraps results in a `GestureBuffer` that requires `N` consecutive identical frames before emitting a `confirmed` event.
- **`ActionDispatcher`** holds a configurable `ACTION_MAP` that can be remapped at runtime. Actions are skipped when the "Enable Actions" toggle is off.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `opencv-python >= 4.8` | Webcam capture & frame processing |
| `mediapipe >= 0.10.30` | Hand landmark detection (Tasks API) |
| `Pillow >= 10.0` | OpenCV → Tkinter frame conversion |
| `numpy >= 1.24` | Numerical operations |
| `pyautogui >= 0.9.54` | Keyboard shortcuts & screenshots |
| `pycaw >= 20240326` | Windows system volume control |
| `comtypes >= 1.4.1` | COM interface for `pycaw` |

> `pycaw` and `comtypes` are Windows-only. Comment them out in `requirements.txt` if running on macOS/Linux — all other features remain functional.

---

## 🤝 Contributing

1. Fork the repo and create a feature branch: `git checkout -b feature/my-feature`
2. Add your gesture mapping to `actions.py` → `ACTION_MAP` and the classification rule to `gesture_classifier.py` → `_classify_raw()`
3. Run the app and verify your gesture fires correctly
4. Open a pull request — please describe the gesture and the action it triggers

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google — hand landmark detection model
- [pycaw](https://github.com/AndreMiras/pycaw) — Windows audio API wrapper
- [PyAutoGUI](https://github.com/asweigart/pyautogui) — cross-platform GUI automation
