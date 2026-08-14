"""
gesture_classifier.py
---------------------
Maps hand landmark data to gesture labels.

Gestures supported (11 total):
  1.  Open Palm      — ✋  all 5 fingers up
  2.  Fist           — ✊  all 5 fingers down
  3.  Thumbs Up      — 👍  only thumb up, pointing upward
  4.  Thumbs Down    — 👎  only thumb up (sideways), pointing downward
  5.  Peace Sign     — ✌️  index + middle up
  6.  Index Up       — ☝️  only index up
  7.  Three Fingers  — 🤟  index + middle + ring up
  8.  OK Sign        — 👌  ring + middle + pinky up, thumb–index pinched
  9.  Call Me        — 🤙  thumb + pinky up
 10.  Spread/Rock    — 🖖  thumb + index + pinky up
 11.  Pinch          — 🤌  thumb + index close, rest down

GestureBuffer provides temporal smoothing: a gesture must be held for
`buffer_size` consecutive frames before it is "confirmed".
"""

from collections import deque
from dataclasses import dataclass

from hand_tracker import HandTracker


# ------------------------------------------------------------------
# Data structures
# ------------------------------------------------------------------

@dataclass
class GestureResult:
    """
    Holds the current classification output.

    Attributes:
        label:       Short gesture name, e.g. 'Peace Sign'.
        emoji:       Unicode emoji for the gesture.
        raw_label:   Unstabilised frame-by-frame label (may flicker).
        stability:   Float 0.0–1.0 indicating how 'confirmed' the gesture is.
        confirmed:   True when the gesture has been held long enough to trigger.
    """
    label:     str
    emoji:     str
    raw_label: str
    stability: float
    confirmed: bool


# Human-readable metadata for each gesture
GESTURE_META: dict[str, dict] = {
    "Open Palm":     {"emoji": "✋", "action_key": "stop"},
    "Fist":          {"emoji": "✊", "action_key": "pause"},
    "Thumbs Up":     {"emoji": "👍", "action_key": "confirm"},
    "Thumbs Down":   {"emoji": "👎", "action_key": "dislike"},
    "Peace Sign":    {"emoji": "✌️", "action_key": "screenshot"},
    "Index Up":      {"emoji": "☝️", "action_key": "next"},
    "Three Fingers": {"emoji": "🤟", "action_key": "previous"},
    "OK Sign":       {"emoji": "👌", "action_key": "select"},
    "Call Me":       {"emoji": "🤙", "action_key": "mute"},
    "Rock/Spread":   {"emoji": "🖖", "action_key": "volume_up"},
    "Pinch":         {"emoji": "🤌", "action_key": "pinch"},
    "Unknown":       {"emoji": "❓", "action_key": None},
}

# Pinch thresholds are ratios of fingertip distance to palm width.
# This keeps detection consistent as the hand changes size in the frame.
PINCH_THRESHOLD = 0.42
OK_PINCH_THRESHOLD = 0.58


# ------------------------------------------------------------------
# Core classifier
# ------------------------------------------------------------------

class GestureClassifier:
    """
    Classifies hand landmarks into gesture labels each frame.

    Args:
        tracker:     HandTracker instance (used for helper methods).
        buffer_size: Number of consecutive identical frames required
                     before a gesture is "confirmed" (anti-flicker).
    """

    def __init__(self, tracker: HandTracker, buffer_size: int = 10):
        self.tracker     = tracker
        self.buffer_size = buffer_size
        self._buffer: deque[str] = deque(maxlen=buffer_size)
        self._confirmed_label: str = "Unknown"
        self._triggered: set[str] = set()  # labels already fired this hold

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def classify(self, hand_landmarks) -> GestureResult:
        """
        Classify landmarks for a single hand and return a GestureResult.

        Args:
            hand_landmarks: MediaPipe single-hand landmark object.

        Returns:
            GestureResult with stability, confirmation flag, and label.
        """
        raw = self._classify_raw(hand_landmarks)
        self._buffer.append(raw)

        # Stability: fraction of the buffer that matches the most recent raw label
        count     = self._buffer.count(raw)
        stability = count / self.buffer_size

        # A gesture is confirmed when the WHOLE buffer is the same label
        # and that label hasn't been fired yet during this hold.
        all_same  = len(set(self._buffer)) == 1 and len(self._buffer) == self.buffer_size
        confirmed = all_same and raw not in self._triggered

        if confirmed:
            self._confirmed_label = raw
            self._triggered.add(raw)
        elif raw != self._confirmed_label:
            # Different gesture appearing — reset trigger tracking
            self._triggered.discard(self._confirmed_label)

        meta = GESTURE_META.get(raw, GESTURE_META["Unknown"])
        return GestureResult(
            label     = raw,
            emoji     = meta["emoji"],
            raw_label = raw,
            stability = stability,
            confirmed = confirmed,
        )

    def reset(self):
        """Clear the smoothing buffer (call on camera stop/restart)."""
        self._buffer.clear()
        self._confirmed_label = "Unknown"
        self._triggered.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _classify_raw(self, hand_landmarks) -> str:
        """Classify one frame using scale-normalised landmark geometry."""
        states = self.tracker.get_finger_states(hand_landmarks)
        lm = hand_landmarks.landmark
        T, I, M, R, P = states

        # Normalise thumb-index distance by palm width. A fixed 0.07
        # threshold was too dependent on how close the hand was to the camera.
        palm_width = max(HandTracker.get_distance(lm, 5, 17), 1e-6)
        pinch_ratio = HandTracker.get_distance(lm, 4, 8) / palm_width

        # Pinch/OK are checked before ordinary finger-state patterns.
        if pinch_ratio < PINCH_THRESHOLD and not M and not R and not P:
            return "Pinch"

        if pinch_ratio < OK_PINCH_THRESHOLD and M and R and P and not I:
            return "OK Sign"

        if T and I and M and R and P:
            return "Open Palm"

        if not T and not I and not M and not R and not P:
            return "Fist"

        if T and not I and not M and not R and not P:
            direction = self.tracker.get_thumb_direction(hand_landmarks)
            if direction == "up":
                return "Thumbs Up"
            if direction == "down":
                return "Thumbs Down"
            return "Unknown"

        # IMPORTANT: the previous code used the same condition for Peace Sign
        # and Index Up, so Index Up could never be reached.
        if not T and I and M and not R and not P:
            return "Peace Sign"

        if not T and I and not M and not R and not P:
            return "Index Up"

        if not T and I and M and R and not P:
            return "Three Fingers"

        if T and not I and not M and not R and P:
            return "Call Me"

        if T and I and not M and not R and P:
            return "Rock/Spread"

        return "Unknown"


# ------------------------------------------------------------------
# Smoothing buffer (standalone, in case caller wants to use separately)
# ------------------------------------------------------------------

class GestureBuffer:
    """
    Standalone temporal smoothing buffer for gesture labels.

    Useful if you want to apply smoothing *after* classification
    without re-instantiating the classifier.
    """

    def __init__(self, size: int = 10):
        self._buf: deque[str] = deque(maxlen=size)
        self.size = size

    def update(self, label: str) -> tuple[str, float, bool]:
        """
        Add a new label and return (stable_label, stability, confirmed).

        confirmed is True only on the first frame the buffer fills
        with the same label.
        """
        self._buf.append(label)
        count     = self._buf.count(label)
        stability = count / self.size
        confirmed = (len(self._buf) == self.size and len(set(self._buf)) == 1)
        return label, stability, confirmed

    def reset(self):
        self._buf.clear()
