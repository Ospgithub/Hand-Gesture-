"""
ui/app_window.py
----------------
GestureControl — Main application window.

Dark-themed Tkinter GUI featuring:
  - Left panel: live camera feed with landmark overlay (OpenCV → PIL → Tkinter)
  - Right sidebar:
      • Gesture display (large emoji + label)
      • Stability progress bar (frames held / threshold)
      • Action log (last 5 triggered actions, timestamped)
      • Start/Stop, Enable/Disable Actions, Settings buttons
  - Settings dialog: camera index, detection confidence, smoothing frames
  - Thread-safe: OpenCV runs in a background thread, GUI updates via .after()

Architecture:
  - AppWindow  : main Tk window + layout
  - _VideoThread: daemon thread; reads frames, classifies gestures, pushes results
  - SettingsDialog: modal Toplevel for configuration
"""

import threading
import queue
import time
import tkinter as tk
from tkinter import ttk, messagebox, font as tkfont
import logging

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# Adjust sys.path so we can import sibling modules when ui/ is a sub-package
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hand_tracker import HandTracker
from gesture_classifier import GestureClassifier, GESTURE_META
from actions import ActionDispatcher

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Colour palette  (dark violet theme)
# ------------------------------------------------------------------
COLOURS = {
    "bg":           "#0f0f1a",
    "bg_panel":     "#17172a",
    "bg_card":      "#1e1e35",
    "accent":       "#7c3aed",
    "accent_light": "#a78bfa",
    "accent_dim":   "#4c1d95",
    "success":      "#10b981",
    "warning":      "#f59e0b",
    "danger":       "#ef4444",
    "text":         "#f0effe",
    "text_muted":   "#94a3b8",
    "separator":    "#2d2d4e",
    "bar_bg":       "#2d2d4e",
    "bar_fill":     "#7c3aed",
    "bar_full":     "#10b981",
}

FONT_FAMILY = "Segoe UI"

# Frame size for the video panel (pixels)
VIDEO_W, VIDEO_H = 680, 480


# ==================================================================
# Video processing thread
# ==================================================================

class _VideoThread(threading.Thread):
    """
    Background daemon thread that:
      1. Opens the webcam.
      2. Reads frames in a loop.
      3. Runs hand tracking + gesture classification.
      4. Puts results into a Queue for the GUI thread to consume.

    Uses threading events to pause/stop cleanly.
    """

    def __init__(
        self,
        result_queue: queue.Queue,
        camera_index: int = 0,
        detection_conf: float = 0.7,
        tracking_conf: float = 0.6,
        buffer_size: int = 10,
        max_hands: int = 2,
    ):
        super().__init__(daemon=True)
        self.result_queue   = result_queue
        self.camera_index   = camera_index
        self.detection_conf = detection_conf
        self.tracking_conf  = tracking_conf
        self.buffer_size    = buffer_size
        self.max_hands      = max_hands

        self._stop_event    = threading.Event()
        self.error: str | None = None

    def run(self):
        try:
            self._capture_loop()
        except Exception as e:
            self.error = str(e)
            logger.exception("Video thread crashed: %s", e)
            self.result_queue.put({"type": "error", "message": str(e)})

    def _capture_loop(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera index {self.camera_index}. "
                "Check your webcam connection and index."
            )

        tracker    = HandTracker(
            max_hands=self.max_hands,
            detection_confidence=self.detection_conf,
            tracking_confidence=self.tracking_conf,
        )
        classifier = GestureClassifier(tracker, buffer_size=self.buffer_size)

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Frame capture failed — retrying...")
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)          # mirror so it feels natural
                results = tracker.process_frame(frame)

                gesture_result  = None
                hands_detected  = 0

                if results.multi_hand_landmarks:
                    hands_detected = len(results.multi_hand_landmarks)
                    # Classify primary hand (first detected)
                    primary_lm   = results.multi_hand_landmarks[0]
                    gesture_result = classifier.classify(primary_lm)
                    tracker.draw_landmarks(frame, results)
                else:
                    classifier.reset()

                # Resize for the panel
                panel = cv2.resize(frame, (VIDEO_W, VIDEO_H))

                self.result_queue.put({
                    "type":          "frame",
                    "frame":         panel,
                    "gesture":       gesture_result,
                    "hands_detected": hands_detected,
                })
        finally:
            cap.release()
            tracker.release()

    def stop(self):
        self._stop_event.set()


# ==================================================================
# Settings dialog
# ==================================================================

class SettingsDialog(tk.Toplevel):
    """
    Modal dialog for configuring camera and detection settings.
    """

    def __init__(self, parent, settings: dict, on_save):
        super().__init__(parent)
        self.title("⚙️  Settings")
        self.configure(bg=COLOURS["bg"])
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self._on_save = on_save
        self._vars   = {}
        self._build(settings)
        self._center_on_parent(parent)

    def _build(self, settings: dict):
        pad = {"padx": 20, "pady": 8}

        # Title
        tk.Label(
            self, text="Settings", bg=COLOURS["bg"], fg=COLOURS["text"],
            font=(FONT_FAMILY, 16, "bold")
        ).pack(**pad, anchor="w")

        _sep(self).pack(fill="x", padx=20, pady=4)

        fields = [
            ("camera_index",    "Camera Index",         "int",   settings.get("camera_index", 0)),
            ("detection_conf",  "Detection Confidence", "float", settings.get("detection_conf", 0.7)),
            ("tracking_conf",   "Tracking Confidence",  "float", settings.get("tracking_conf", 0.6)),
            ("buffer_size",     "Smoothing Frames (N)", "int",   settings.get("buffer_size", 10)),
            ("max_hands",       "Max Hands",            "int",   settings.get("max_hands", 2)),
        ]

        for key, label, dtype, default in fields:
            row = tk.Frame(self, bg=COLOURS["bg"])
            row.pack(fill="x", **pad)
            tk.Label(
                row, text=label, bg=COLOURS["bg"], fg=COLOURS["text_muted"],
                font=(FONT_FAMILY, 10), width=24, anchor="w"
            ).pack(side="left")
            var = tk.StringVar(value=str(default))
            self._vars[key] = (var, dtype)
            tk.Entry(
                row, textvariable=var, bg=COLOURS["bg_card"], fg=COLOURS["text"],
                relief="flat", font=(FONT_FAMILY, 10),
                insertbackground=COLOURS["accent_light"],
                width=14
            ).pack(side="left", padx=(8, 0))

        _sep(self).pack(fill="x", padx=20, pady=8)

        # Buttons
        btn_row = tk.Frame(self, bg=COLOURS["bg"])
        btn_row.pack(fill="x", padx=20, pady=(0, 16))

        _btn(btn_row, "Cancel", self.destroy, style="outline").pack(side="right", padx=(8, 0))
        _btn(btn_row, "  Save  ", self._save, style="primary").pack(side="right")

    def _save(self):
        result = {}
        for key, (var, dtype) in self._vars.items():
            try:
                raw = var.get().strip()
                result[key] = int(raw) if dtype == "int" else float(raw)
            except ValueError:
                messagebox.showerror(
                    "Invalid Input",
                    f"'{key}' must be a {dtype}.",
                    parent=self
                )
                return
        self._on_save(result)
        self.destroy()

    def _center_on_parent(self, parent):
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width()  - self.winfo_width())  // 2
        y = parent.winfo_y() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")


# ==================================================================
# Helper widget factories
# ==================================================================

def _sep(parent) -> tk.Frame:
    """Thin horizontal separator."""
    return tk.Frame(parent, height=1, bg=COLOURS["separator"])


def _btn(parent, text: str, command, style: str = "primary") -> tk.Button:
    """Styled button factory."""
    if style == "primary":
        bg, fg, active_bg = COLOURS["accent"], COLOURS["text"], COLOURS["accent_light"]
    elif style == "danger":
        bg, fg, active_bg = COLOURS["danger"], COLOURS["text"], "#f87171"
    elif style == "success":
        bg, fg, active_bg = COLOURS["success"], "#f0fff4", "#34d399"
    else:  # outline
        bg, fg, active_bg = COLOURS["bg_card"], COLOURS["text_muted"], COLOURS["bg_card"]
    return tk.Button(
        parent, text=text, command=command,
        bg=bg, fg=fg, activebackground=active_bg, activeforeground=COLOURS["text"],
        relief="flat", bd=0, padx=14, pady=6, cursor="hand2",
        font=(FONT_FAMILY, 10, "bold")
    )


# ==================================================================
# Main application window
# ==================================================================

class AppWindow:
    """
    GestureControl main application window.

    Manages:
    - Tkinter root lifecycle
    - Camera thread start/stop
    - UI layout and continuous frame rendering
    - Gesture display and action log
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("GestureControl")
        self.root.configure(bg=COLOURS["bg"])
        self.root.resizable(False, False)

        # State
        self._video_thread: _VideoThread | None = None
        self._result_queue  = queue.Queue(maxsize=4)
        self._running       = False
        self._photo         = None      # Keep reference to avoid GC
        self._last_gesture  = "—"
        self._last_emoji    = "🤚"
        self._stability     = 0.0
        self._action_enabled = tk.BooleanVar(value=True)

        # Settings (with defaults)
        self._settings = {
            "camera_index":   0,
            "detection_conf": 0.7,
            "tracking_conf":  0.6,
            "buffer_size":    10,
            "max_hands":      2,
        }

        # Action dispatcher (shared with thread indirectly via callbacks)
        self._dispatcher = ActionDispatcher(log_size=50)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        # Auto-start camera after the window is fully drawn
        self.root.after(500, self._start_camera)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        """Construct the full window layout."""
        # Root grid: three columns — video | info sidebar | gesture panel
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)
        self.root.columnconfigure(2, weight=0)
        self.root.rowconfigure(0, weight=1)

        self._build_video_panel()
        self._build_sidebar()
        self._build_gesture_panel()
        self._build_titlebar()

    def _build_titlebar(self):
        """Thin top bar with branding."""
        bar = tk.Frame(self.root, bg=COLOURS["accent_dim"], height=36)
        bar.place(x=0, y=0, relwidth=1)

        tk.Label(
            bar, text=" 👁  GestureControl", bg=COLOURS["accent_dim"],
            fg=COLOURS["text"], font=(FONT_FAMILY, 12, "bold")
        ).pack(side="left", padx=16, pady=6)

        tk.Label(
            bar,
            text="Real-Time Hand Gesture Recognition",
            bg=COLOURS["accent_dim"], fg=COLOURS["accent_light"],
            font=(FONT_FAMILY, 9)
        ).pack(side="left")

    def _build_video_panel(self):
        """Left panel: video feed."""
        panel = tk.Frame(
            self.root, bg=COLOURS["bg_panel"],
            width=VIDEO_W, height=VIDEO_H + 36 + 20,
            relief="flat"
        )
        panel.grid(row=0, column=0, sticky="nsew")
        panel.pack_propagate(False)

        # Spacer for titlebar
        tk.Frame(panel, bg=COLOURS["bg_panel"], height=36).pack(fill="x")

        # Canvas to render OpenCV frames
        self._canvas = tk.Canvas(
            panel, width=VIDEO_W, height=VIDEO_H,
            bg="#000000", highlightthickness=0
        )
        self._canvas.pack(padx=10, pady=10)

        # Status strip below video
        status_strip = tk.Frame(panel, bg=COLOURS["bg_panel"])
        status_strip.pack(fill="x", padx=10, pady=(0, 8))

        self._status_dot = tk.Label(
            status_strip, text="●", bg=COLOURS["bg_panel"],
            fg=COLOURS["warning"], font=(FONT_FAMILY, 10)
        )
        self._status_dot.pack(side="left")

        self._status_label = tk.Label(
            status_strip, text=" Connecting…",
            bg=COLOURS["bg_panel"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 9)
        )
        self._status_label.pack(side="left")

        self._hands_label = tk.Label(
            status_strip, text="Hands: 0",
            bg=COLOURS["bg_panel"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 9)
        )
        self._hands_label.pack(side="right", padx=8)

    def _build_sidebar(self):
        """Right sidebar with gesture info, log, and controls."""
        sb = tk.Frame(self.root, bg=COLOURS["bg"], width=320)
        sb.grid(row=0, column=1, sticky="nsew")
        sb.pack_propagate(False)

        # Titlebar spacer
        tk.Frame(sb, bg=COLOURS["bg"], height=36).pack(fill="x")

        # ---- Gesture display card ----
        self._build_gesture_card(sb)

        # ---- Stability bar ----
        self._build_stability_bar(sb)

        # ---- Action log ----
        self._build_action_log(sb)

        # ---- Controls ----
        self._build_controls(sb)

    def _build_gesture_card(self, parent):
        card = tk.Frame(parent, bg=COLOURS["bg_card"], padx=16, pady=16)
        card.pack(fill="x", padx=16, pady=(12, 0))

        tk.Label(
            card, text="CURRENT GESTURE",
            bg=COLOURS["bg_card"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 8, "bold")
        ).pack(anchor="w")

        # Emoji display
        self._gesture_emoji_lbl = tk.Label(
            card, text="🤚",
            bg=COLOURS["bg_card"], fg=COLOURS["text"],
            font=(FONT_FAMILY, 52)
        )
        self._gesture_emoji_lbl.pack(pady=(4, 0))

        # Gesture name
        self._gesture_name_lbl = tk.Label(
            card, text="—",
            bg=COLOURS["bg_card"], fg=COLOURS["accent_light"],
            font=(FONT_FAMILY, 18, "bold")
        )
        self._gesture_name_lbl.pack()

        # Action key
        self._action_lbl = tk.Label(
            card, text="",
            bg=COLOURS["bg_card"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 9)
        )
        self._action_lbl.pack(pady=(2, 0))

    def _build_stability_bar(self, parent):
        frame = tk.Frame(parent, bg=COLOURS["bg"], padx=16, pady=0)
        frame.pack(fill="x", padx=16, pady=(10, 0))

        header = tk.Frame(frame, bg=COLOURS["bg"])
        header.pack(fill="x")
        tk.Label(
            header, text="STABILITY",
            bg=COLOURS["bg"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 8, "bold")
        ).pack(side="left")
        self._stability_pct_lbl = tk.Label(
            header, text="0 %",
            bg=COLOURS["bg"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 8)
        )
        self._stability_pct_lbl.pack(side="right")

        # Bar container
        bar_bg = tk.Frame(frame, bg=COLOURS["bar_bg"], height=8)
        bar_bg.pack(fill="x", pady=(4, 0))
        bar_bg.pack_propagate(False)

        self._stability_bar = tk.Frame(bar_bg, bg=COLOURS["bar_fill"], height=8, width=0)
        self._stability_bar.place(x=0, y=0, height=8)

        # Remember bar width
        self._bar_container = bar_bg

    def _build_action_log(self, parent):
        frame = tk.Frame(parent, bg=COLOURS["bg"], padx=16)
        frame.pack(fill="both", expand=True, padx=16, pady=(14, 0))

        tk.Label(
            frame, text="ACTION LOG",
            bg=COLOURS["bg"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 8, "bold")
        ).pack(anchor="w", pady=(0, 4))

        _sep(frame).pack(fill="x", pady=(0, 6))

        # Scrollable text widget for log
        log_frame = tk.Frame(frame, bg=COLOURS["bg_card"])
        log_frame.pack(fill="both", expand=True)

        self._log_text = tk.Text(
            log_frame,
            bg=COLOURS["bg_card"], fg=COLOURS["text"],
            relief="flat", state="disabled",
            font=(FONT_FAMILY, 9),
            wrap="word", height=8,
            selectbackground=COLOURS["accent_dim"],
            insertbackground=COLOURS["accent"],
            padx=8, pady=6
        )
        self._log_text.pack(fill="both", expand=True)

        # Configure text tags
        self._log_text.tag_configure("ts",      foreground=COLOURS["text_muted"])
        self._log_text.tag_configure("gesture", foreground=COLOURS["accent_light"], font=(FONT_FAMILY, 9, "bold"))
        self._log_text.tag_configure("result",  foreground=COLOURS["success"])

        # Hook action dispatcher to log
        self._dispatcher.on_log_entry = self._append_log_entry

    def _build_gesture_panel(self):
        """Right panel: gesture reference card listing all supported gestures."""
        panel = tk.Frame(self.root, bg=COLOURS["bg_panel"], width=240)
        panel.grid(row=0, column=2, sticky="nsew")
        panel.pack_propagate(False)

        # Titlebar spacer
        tk.Frame(panel, bg=COLOURS["bg_panel"], height=36).pack(fill="x")

        # Header
        header = tk.Frame(panel, bg=COLOURS["bg_panel"], padx=12, pady=10)
        header.pack(fill="x")
        tk.Label(
            header, text="🖐  GESTURE GUIDE",
            bg=COLOURS["bg_panel"], fg=COLOURS["accent_light"],
            font=(FONT_FAMILY, 10, "bold")
        ).pack(anchor="w")
        tk.Label(
            header, text="Supported gestures & actions",
            bg=COLOURS["bg_panel"], fg=COLOURS["text_muted"],
            font=(FONT_FAMILY, 7)
        ).pack(anchor="w")

        _sep(panel).pack(fill="x", padx=10)

        # Scrollable canvas
        container = tk.Frame(panel, bg=COLOURS["bg_panel"])
        container.pack(fill="both", expand=True, padx=4, pady=6)

        canvas = tk.Canvas(
            container, bg=COLOURS["bg_panel"],
            highlightthickness=0, bd=0
        )
        scrollbar = tk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=COLOURS["bg_panel"])

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Bind mouse wheel
        def _on_wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_wheel)

        # Gesture rows
        gesture_list = [
            ("✋", "Open Palm",     "Stop"),
            ("✊", "Fist",          "Pause"),
            ("👍", "Thumbs Up",    "Confirm"),
            ("👎", "Thumbs Down",  "Dislike"),
            ("✌️", "Peace Sign",   "Screenshot"),
            ("☝️", "Index Up",     "Next →"),
            ("🤟", "Three Fingers", "← Previous"),
            ("👌", "OK Sign",      "Select"),
            ("🤙", "Call Me",      "Mute"),
            ("🖖", "Rock/Spread",  "Volume Up"),
            ("🤌", "Pinch",        "Zoom"),
        ]

        for emoji, name, action in gesture_list:
            row = tk.Frame(
                scroll_frame, bg=COLOURS["bg_card"],
                padx=10, pady=7
            )
            row.pack(fill="x", padx=6, pady=3)

            # Emoji
            tk.Label(
                row, text=emoji,
                bg=COLOURS["bg_card"], fg=COLOURS["text"],
                font=(FONT_FAMILY, 20), width=2
            ).pack(side="left")

            # Text block
            txt = tk.Frame(row, bg=COLOURS["bg_card"])
            txt.pack(side="left", padx=(8, 0))
            tk.Label(
                txt, text=name,
                bg=COLOURS["bg_card"], fg=COLOURS["text"],
                font=(FONT_FAMILY, 9, "bold"), anchor="w"
            ).pack(anchor="w")
            tk.Label(
                txt, text=f"→ {action}",
                bg=COLOURS["bg_card"], fg=COLOURS["accent_light"],
                font=(FONT_FAMILY, 8), anchor="w"
            ).pack(anchor="w")

            # Hover highlight
            def _enter(e, r=row): r.config(bg=COLOURS["accent_dim"])
            def _leave(e, r=row): r.config(bg=COLOURS["bg_card"])
            row.bind("<Enter>", _enter)
            row.bind("<Leave>", _leave)

    def _build_controls(self, parent):
        ctrl = tk.Frame(parent, bg=COLOURS["bg"], padx=16, pady=12)
        ctrl.pack(fill="x", padx=16, pady=(12, 16))

        # Stop button (camera starts automatically)
        self._stop_btn = _btn(ctrl, "■  Stop Camera", self._stop_camera, style="danger")
        self._stop_btn.pack(fill="x", pady=(0, 8))
        self._stop_btn.config(state="disabled")

        # Actions toggle + Settings
        row2 = tk.Frame(ctrl, bg=COLOURS["bg"])
        row2.pack(fill="x")

        self._action_toggle_btn = tk.Button(
            row2, text="⚡  Actions: ON",
            command=self._toggle_actions,
            bg=COLOURS["accent"], fg=COLOURS["text"],
            activebackground=COLOURS["accent_light"],
            activeforeground=COLOURS["text"],
            relief="flat", bd=0, padx=10, pady=6, cursor="hand2",
            font=(FONT_FAMILY, 9, "bold")
        )
        self._action_toggle_btn.pack(side="left", fill="x", expand=True)

        _btn(row2, "⚙️  Settings", self._open_settings, style="outline").pack(
            side="left", padx=(8, 0)
        )

    # ------------------------------------------------------------------
    # Camera control
    # ------------------------------------------------------------------

    def _start_camera(self):
        if self._running:
            return

        self._running = True
        self._stop_btn.config(state="normal")
        self._status_dot.config(fg=COLOURS["success"])
        self._status_label.config(text=" Camera Active", fg=COLOURS["success"])

        self._video_thread = _VideoThread(
            result_queue   = self._result_queue,
            camera_index   = self._settings["camera_index"],
            detection_conf = self._settings["detection_conf"],
            tracking_conf  = self._settings["tracking_conf"],
            buffer_size    = self._settings["buffer_size"],
            max_hands      = self._settings["max_hands"],
        )
        self._video_thread.start()
        self._poll_queue()

    def _stop_camera(self):
        if not self._running:
            return
        self._running = False
        if self._video_thread:
            self._video_thread.stop()
            self._video_thread = None

        self._stop_btn.config(state="disabled")
        self._status_dot.config(fg=COLOURS["danger"])
        self._status_label.config(text=" Camera Off", fg=COLOURS["text_muted"])
        self._hands_label.config(text="Hands: 0")
        self._set_placeholder_frame()
        self._update_gesture_display("—", "🤚", "", 0.0)

    # ------------------------------------------------------------------
    # Queue polling (runs in GUI thread via .after())
    # ------------------------------------------------------------------

    def _poll_queue(self):
        """Called every ~16 ms to drain the result queue and update the UI."""
        if not self._running:
            return

        try:
            while True:
                item = self._result_queue.get_nowait()

                if item["type"] == "error":
                    self._stop_camera()
                    messagebox.showerror(
                        "Camera Error",
                        f"Video thread error:\n{item['message']}\n\n"
                        "Check your webcam and try again.",
                        parent=self.root
                    )
                    return

                if item["type"] == "frame":
                    self._render_frame(item["frame"])
                    self._hands_label.config(
                        text=f"Hands: {item['hands_detected']}"
                    )

                    gr = item.get("gesture")
                    if gr:
                        meta = GESTURE_META.get(gr.label, {})
                        action_key = meta.get("action_key", "")
                        self._update_gesture_display(
                            gr.label, gr.emoji,
                            f"→ {action_key}" if action_key else "",
                            gr.stability
                        )
                        if gr.confirmed:
                            self._dispatcher.dispatch(gr.label)
                    else:
                        self._update_gesture_display("—", "🤚", "", 0.0)

        except queue.Empty:
            pass

        # Schedule next poll at ~60 fps
        self.root.after(16, self._poll_queue)

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------

    def _render_frame(self, frame: np.ndarray):
        """Convert OpenCV BGR frame → Tkinter PhotoImage and display it."""
        if not PIL_AVAILABLE:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image=img)
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo)

    def _set_placeholder_frame(self):
        """Show a dark placeholder when camera is off."""
        if not PIL_AVAILABLE:
            return
        img = Image.new("RGB", (VIDEO_W, VIDEO_H), color="#0a0a14")
        draw = ImageDraw.Draw(img)
        cx, cy = VIDEO_W // 2, VIDEO_H // 2
        draw.rounded_rectangle(
            [cx - 60, cy - 40, cx + 60, cy + 40],
            radius=8, outline="#2d2d4e", width=3
        )
        draw.ellipse([cx - 25, cy - 25, cx + 25, cy + 25], outline="#2d2d4e", width=3)
        draw.text((cx, cy + 70), "Camera stopped", fill="#2d2d4e", anchor="mm")
        self._photo = ImageTk.PhotoImage(image=img)
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo)

    def _update_gesture_display(
        self, label: str, emoji: str, action_hint: str, stability: float
    ):
        """Update gesture card + stability bar."""
        self._gesture_emoji_lbl.config(text=emoji)
        self._gesture_name_lbl.config(text=label)
        self._action_lbl.config(text=action_hint)

        # Stability bar
        self._stability_pct_lbl.config(text=f"{int(stability * 100)} %")
        self._bar_container.update_idletasks()
        bar_w = self._bar_container.winfo_width()
        fill_w = int(bar_w * stability)
        colour = COLOURS["bar_full"] if stability >= 1.0 else COLOURS["bar_fill"]
        self._stability_bar.config(bg=colour)
        self._stability_bar.place(x=0, y=0, width=fill_w, height=8)

    def _append_log_entry(self, entry: dict):
        """Append a new action log entry to the text widget (thread-safe via after)."""
        def _do():
            self._log_text.config(state="normal")
            self._log_text.insert("end", f"[{entry['timestamp']}] ", "ts")
            self._log_text.insert("end", f"{entry['gesture']}", "gesture")
            self._log_text.insert("end", f"\n  ↳ {entry['result']}\n\n", "result")
            self._log_text.see("end")
            self._log_text.config(state="disabled")
        self.root.after(0, _do)

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------

    def _toggle_actions(self):
        self._dispatcher.enabled = not self._dispatcher.enabled
        if self._dispatcher.enabled:
            self._action_toggle_btn.config(
                text="⚡  Actions: ON", bg=COLOURS["accent"]
            )
        else:
            self._action_toggle_btn.config(
                text="⚡  Actions: OFF", bg=COLOURS["bg_card"]
            )

    def _open_settings(self):
        SettingsDialog(self.root, self._settings, self._apply_settings)

    def _apply_settings(self, new_settings: dict):
        self._stop_camera()
        self._settings.update(new_settings)
        self.root.after(300, self._start_camera)

    # ------------------------------------------------------------------
    # Window lifecycle
    # ------------------------------------------------------------------

    def _on_close(self):
        """Gracefully stop the camera thread before destroying the window."""
        self._stop_camera()
        self.root.after(200, self.root.destroy)
