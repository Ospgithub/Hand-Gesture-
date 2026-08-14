"""
hand_tracker.py
---------------
Wraps MediaPipe Hand Landmarker (Tasks API, v0.10+) for clean integration
with the rest of the pipeline.

The public interface intentionally mirrors the old mp.solutions.hands API
so that gesture_classifier, main, and the UI require no changes.

Usage:
    tracker = HandTracker(max_hands=1, detection_confidence=0.7)
    results = tracker.process_frame(frame)
    if results.multi_hand_landmarks:
        states = tracker.get_finger_states(results.multi_hand_landmarks[0])
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import drawing_utils as mp_draw
from mediapipe.tasks.python.vision import drawing_styles as mp_styles
from mediapipe.tasks.python.vision import HandLandmarksConnections
import numpy as np
import math
import urllib.request
import os


# ---------------------------------------------------------------------------
# Model download helper
# ---------------------------------------------------------------------------

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def _ensure_model() -> str:
    """Download the hand landmarker model if it isn't already present."""
    if not os.path.exists(_MODEL_PATH):
        print("[HandTracker] Downloading hand_landmarker.task model (~9 MB) …")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[HandTracker] Model downloaded successfully.")
    return _MODEL_PATH


# ---------------------------------------------------------------------------
# Compatibility shim — mimics the old mp.solutions.hands result object
# ---------------------------------------------------------------------------

class _LandmarkPoint:
    """Mimics a single MediaPipe NormalizedLandmark (x, y, z attributes)."""
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


class _HandLandmarks:
    """
    Mimics the old hand_landmarks object:
        hand_landmarks.landmark  ->  list of _LandmarkPoint
    Also stores the original Tasks-API landmark list for drawing.
    """
    def __init__(self, raw_landmarks):
        # raw_landmarks: list[mediapipe NormalizedLandmark]
        self._raw = raw_landmarks
        self.landmark = [_LandmarkPoint(lm.x, lm.y, lm.z) for lm in raw_landmarks]


class _Results:
    """
    Mimics the old mp.solutions.hands.Hands.process() return value so that
    the rest of the codebase is unaffected.

    Attributes:
        multi_hand_landmarks : list[_HandLandmarks] | None
        multi_handedness     : list | None
    """
    def __init__(self, hand_landmarks_list, handedness_list):
        if hand_landmarks_list:
            self.multi_hand_landmarks = [
                _HandLandmarks(lms) for lms in hand_landmarks_list
            ]
            self.multi_handedness = handedness_list
        else:
            self.multi_hand_landmarks = None
            self.multi_handedness = None


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

_HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS


class HandTracker:
    """
    A clean wrapper around MediaPipe Hand Landmarker (Tasks API, v1.0+).

    Provides:
    - Frame processing (BGR -> landmark detection)
    - Finger state extraction (up/down for each finger)
    - Landmark overlay drawing
    - Distance helpers for pinch/OK detection
    """

    # MediaPipe landmark indices for fingertips and second knuckles (PIP joints)
    FINGERTIP_IDS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky
    PIP_IDS       = [2, 6, 10, 14, 18]   # second knuckle of each finger

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.6,
    ):
        """
        Args:
            max_hands:             Maximum number of hands to detect.
            detection_confidence:  Minimum confidence for initial detection.
            tracking_confidence:   Minimum confidence for tracking across frames.
        """
        model_path = _ensure_model()

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._frame_ts_ms = 0  # monotonic timestamp in milliseconds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> _Results:
        """
        Run MediaPipe inference on a BGR OpenCV frame.

        Args:
            frame: BGR image from OpenCV.

        Returns:
            A _Results object that mimics the old mp.solutions result.
            Access .multi_hand_landmarks and .multi_handedness.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts_ms += 33  # ~30 fps; must be strictly monotonically increasing
        detection = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)

        return _Results(detection.hand_landmarks, detection.handedness)

    def draw_landmarks(self, frame: np.ndarray, results: _Results) -> np.ndarray:
        """
        Draw hand skeleton and landmark dots onto *frame* (in-place).

        Args:
            frame:   BGR image to annotate.
            results: _Results object from process_frame().

        Returns:
            Annotated frame (same object, modified in-place).
        """
        if not results.multi_hand_landmarks:
            return frame

        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_lms._raw,
                _HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )
        return frame

    @staticmethod
    def _point(lm, idx):
        p = lm[idx]
        return np.array([p.x, p.y, p.z], dtype=float)

    @staticmethod
    def _distance3d(lm, idx1: int, idx2: int) -> float:
        a = HandTracker._point(lm, idx1)
        b = HandTracker._point(lm, idx2)
        return float(np.linalg.norm(a - b))

    @staticmethod
    def _angle(a, b, c) -> float:
        """Return angle ABC in degrees."""
        ba = a - b
        bc = c - b
        denom = np.linalg.norm(ba) * np.linalg.norm(bc)
        if denom < 1e-9:
            return 0.0
        value = float(np.dot(ba, bc) / denom)
        return math.degrees(math.acos(float(np.clip(value, -1.0, 1.0))))

    def get_finger_states(self, hand_landmarks) -> list:
        """
        Return [thumb, index, middle, ring, pinky] extension states.

        Uses 3-D joint angles and wrist-relative reach instead of comparing
        only image Y coordinates. This is more reliable when the hand is
        rotated or tilted in front of the camera.
        """
        lm = hand_landmarks.landmark

        # Normalise thresholds to hand size so accuracy is stable as the
        # hand moves closer to or farther from the camera.
        palm_scale = max(
            self._distance3d(lm, 0, 9),
            self._distance3d(lm, 5, 17),
            1e-6,
        )

        states = []

        # Thumb: MCP -> IP -> TIP should be close to straight when extended.
        thumb_angle = self._angle(
            self._point(lm, 2), self._point(lm, 3), self._point(lm, 4)
        )
        thumb_reach = self._distance3d(lm, 0, 4) > (
            self._distance3d(lm, 0, 3) + 0.10 * palm_scale
        )
        states.append(thumb_angle > 145.0 and thumb_reach)

        # Other fingers: use PIP angle plus radial reach. This avoids
        # falsely calling a curled finger "up" just because its tip is
        # above the PIP in the camera image.
        finger_triplets = [
            (5, 6, 8),     # index MCP, PIP, TIP
            (9, 10, 12),   # middle
            (13, 14, 16),  # ring
            (17, 18, 20),  # pinky
        ]

        for mcp, pip, tip in finger_triplets:
            angle = self._angle(
                self._point(lm, mcp),
                self._point(lm, pip),
                self._point(lm, tip),
            )
            reach = self._distance3d(lm, 0, tip) > (
                self._distance3d(lm, 0, pip) + 0.08 * palm_scale
            )
            states.append(angle > 150.0 and reach)

        return states

    def get_landmark_coords(
        self, hand_landmarks, frame_shape: tuple
    ) -> list:
        """
        Convert normalised landmark coordinates to pixel coordinates.

        Args:
            hand_landmarks: A single hand's _HandLandmarks.
            frame_shape:    (height, width) of the frame.

        Returns:
            List of 21 (x, y) pixel tuples.
        """
        h, w = frame_shape[:2]
        return [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

    @staticmethod
    def get_distance(lm, idx1: int, idx2: int) -> float:
        """
        Euclidean distance between two landmarks (normalised space, 0-1).

        Args:
            lm:   hand_landmarks.landmark list.
            idx1: Index of first landmark.
            idx2: Index of second landmark.

        Returns:
            Float distance in normalised units.
        """
        p1 = lm[idx1]
        p2 = lm[idx2]
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def get_thumb_direction(self, hand_landmarks) -> str:
        """
        Determine if the thumb is pointing 'up' or 'down' for thumbs gestures.

        Uses the y-coordinate of the thumb tip vs the thumb MCP base.

        Returns:
            'up' | 'down' | 'neutral'
        """
        lm  = hand_landmarks.landmark
        tip = lm[4]   # thumb tip
        mcp = lm[2]   # thumb MCP (base)
        if tip.y < mcp.y - 0.05:
            return "up"
        elif tip.y > mcp.y + 0.05:
            return "down"
        return "neutral"

    def release(self):
        """Release MediaPipe resources."""
        self._landmarker.close()
