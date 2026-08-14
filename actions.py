"""
actions.py
----------
Maps confirmed gesture labels to system actions.

Actions are executed only when:
  1. The gesture is "confirmed" (held for N frames).
  2. The action mapping is enabled (togglable from the UI).

Available actions:
  - screenshot    → captures screen via pyautogui
  - volume_up     → increases system volume (Windows: pycaw / fallback)
  - volume_down   → decreases system volume
  - next_slide    → sends Right arrow key
  - prev_slide    → sends Left arrow key
  - mute          → toggles mute (platform-specific)
  - stop / pause / confirm / dislike / select / pinch → logged only

All actions are safe to call even if optional dependencies (pyautogui,
pycaw) are not installed — they fall back to logging.
"""

import logging
import os
import datetime
from typing import Callable

logger = logging.getLogger(__name__)

# Optional dependency guards
try:
    import pyautogui
    pyautogui.FAILSAFE = True  # move mouse to corner to abort
    PYAUTOGUI_AVAILABLE = True
except ImportError:
    PYAUTOGUI_AVAILABLE = False
    logger.warning("pyautogui not found — keyboard/screenshot actions will be logged only.")

try:
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    import comtypes
    _devices  = AudioUtilities.GetSpeakers()
    _interface = _devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    _volume   = cast(_interface, POINTER(IAudioEndpointVolume))
    PYCAW_AVAILABLE = True
except Exception:
    PYCAW_AVAILABLE = False
    _volume = None
    logger.warning("pycaw not found — volume actions will be logged only.")


# ------------------------------------------------------------------
# Action implementations
# ------------------------------------------------------------------

def _do_screenshot() -> str:
    """Capture a screenshot and save to the user's Pictures folder."""
    if not PYAUTOGUI_AVAILABLE:
        return "Screenshot (logged — pyautogui not installed)"
    try:
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(os.path.expanduser("~"), "Pictures", f"gesture_{ts}.png")
        pyautogui.screenshot(path)
        return f"Screenshot saved → {path}"
    except Exception as e:
        return f"Screenshot failed: {e}"


def _do_volume_up() -> str:
    """Increase system volume by ~6 dB (one step)."""
    if PYCAW_AVAILABLE and _volume is not None:
        try:
            current = _volume.GetMasterVolumeLevel()
            _volume.SetMasterVolumeLevel(min(current + 2.0, 0.0), None)
            return "Volume increased"
        except Exception as e:
            return f"Volume up failed: {e}"
    if PYAUTOGUI_AVAILABLE:
        pyautogui.press("volumeup")
        return "Volume Up (key)"
    return "Volume Up (logged)"


def _do_volume_down() -> str:
    """Decrease system volume by ~6 dB (one step)."""
    if PYCAW_AVAILABLE and _volume is not None:
        try:
            current = _volume.GetMasterVolumeLevel()
            _volume.SetMasterVolumeLevel(max(current - 2.0, -65.25), None)
            return "Volume decreased"
        except Exception as e:
            return f"Volume down failed: {e}"
    if PYAUTOGUI_AVAILABLE:
        pyautogui.press("volumedown")
        return "Volume Down (key)"
    return "Volume Down (logged)"


def _do_mute() -> str:
    """Toggle system mute."""
    if PYAUTOGUI_AVAILABLE:
        pyautogui.press("volumemute")
        return "Mute toggled"
    return "Mute toggled (logged)"


def _do_next() -> str:
    """Send Right arrow key (next slide / track)."""
    if PYAUTOGUI_AVAILABLE:
        pyautogui.press("right")
        return "→ Next"
    return "Next (logged)"


def _do_prev() -> str:
    """Send Left arrow key (previous slide / track)."""
    if PYAUTOGUI_AVAILABLE:
        pyautogui.press("left")
        return "← Previous"
    return "Previous (logged)"


def _do_log(label: str) -> Callable[[], str]:
    """Return a no-op action that just logs the gesture name."""
    def _action() -> str:
        return f"Gesture: {label}"
    return _action


# ------------------------------------------------------------------
# Action map
# ------------------------------------------------------------------

# Maps gesture label → callable that returns a human-readable result string
ACTION_MAP: dict[str, Callable[[], str]] = {
    "Open Palm":     _do_log("Open Palm — Stop"),
    "Fist":          _do_log("Fist — Pause"),
    "Thumbs Up":     _do_log("Thumbs Up — Confirm"),
    "Thumbs Down":   _do_log("Thumbs Down — Dislike"),
    "Peace Sign":    _do_screenshot,
    "Index Up":      _do_next,
    "Three Fingers": _do_prev,
    "OK Sign":       _do_log("OK Sign — Select"),
    "Call Me":       _do_mute,
    "Rock/Spread":   _do_volume_up,
    "Pinch":         _do_log("Pinch — Zoom"),
}


class ActionDispatcher:
    """
    Dispatches gesture actions and maintains a log of recent triggers.

    Args:
        log_size: Number of recent action entries to keep in memory.
    """

    def __init__(self, log_size: int = 50):
        self.enabled  = True            # toggled by the UI Enable/Disable button
        self._log_size = log_size
        self._log: list[dict] = []
        # Allow UI or other code to hook into new log entries
        self.on_log_entry: Callable[[dict], None] | None = None

    def dispatch(self, gesture_label: str) -> str | None:
        """
        Execute the action mapped to *gesture_label* (if enabled).

        Args:
            gesture_label: Confirmed gesture name, e.g. 'Peace Sign'.

        Returns:
            Human-readable result string, or None if actions are disabled.
        """
        if not self.enabled:
            return None

        action_fn = ACTION_MAP.get(gesture_label)
        if action_fn is None:
            return None

        try:
            result = action_fn()
        except Exception as e:
            result = f"Error: {e}"
            logger.error("Action error for %s: %s", gesture_label, e)

        entry = {
            "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
            "gesture":   gesture_label,
            "result":    result,
        }
        self._log.append(entry)
        if len(self._log) > self._log_size:
            self._log.pop(0)

        if self.on_log_entry:
            self.on_log_entry(entry)

        logger.info("Action dispatched — %s → %s", gesture_label, result)
        return result

    def get_recent_log(self, n: int = 5) -> list[dict]:
        """Return the last *n* action log entries (newest last)."""
        return self._log[-n:]

    def remap(self, gesture_label: str, action_fn: Callable[[], str]):
        """
        Reassign the action for a gesture at runtime.

        Args:
            gesture_label: Gesture name to remap.
            action_fn:     New callable returning a result string.
        """
        ACTION_MAP[gesture_label] = action_fn

    def get_action_map(self) -> dict[str, str]:
        """Return a snapshot of gesture → action-function names for display."""
        return {k: fn.__name__ if hasattr(fn, "__name__") else str(fn)
                for k, fn in ACTION_MAP.items()}
