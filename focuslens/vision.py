"""Eye Aspect Ratio and head-pose analysis using MediaPipe Face Landmarker.

The EAR formula follows the LearnOpenCV driver-drowsiness article:

    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

with six landmarks per eye.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import sys
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

from .config import MODEL_URL

LOGGER = logging.getLogger(__name__)

# MediaPipe Face Mesh indices for the six EAR points in article order p1..p6.
# Right eye (image-left) and left eye (image-right).
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class FaceReading:
    face_present: bool
    ear: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    right_eye: tuple[tuple[float, float], ...] = ()
    left_eye: tuple[tuple[float, float], ...] = ()

    def eyes_closed(self, threshold: float) -> bool:
        return self.ear is not None and self.ear < threshold

    def head_ok(self, max_angle_degrees: float) -> bool:
        if self.yaw is None or self.pitch is None:
            return True
        return (
            abs(self.yaw) <= max_angle_degrees and abs(self.pitch) <= max_angle_degrees
        )


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(points: list[tuple[float, float]]) -> float:
    """EAR for six points ordered p1..p6 around the eye."""
    p1, p2, p3, p4, p5, p6 = points
    horizontal = _distance(p1, p4)
    if horizontal <= 1e-6:
        return 0.0
    return (_distance(p2, p6) + _distance(p3, p5)) / (2.0 * horizontal)


def _euler_angles(matrix: np.ndarray) -> tuple[float, float]:
    """Return (yaw, pitch) in degrees from a 4x4 face transformation matrix."""
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    # RQDecomp3x3 returns the Euler angles first; the tuple layout has changed
    # across OpenCV versions, so only rely on index 0.
    angles = cv2.RQDecomp3x3(rotation)[0]
    return float(angles[1]), float(angles[0])


@contextmanager
def _silence_native_stderr():
    """Hide LiteRT's startup INFO banner while keeping Python exceptions.

    MediaPipe 1.3 prints a noisy native log (including a benign
    ``ALREADY_EXISTS`` message) whenever a task is created. The messages are
    written below Python's logging layer, so the only way to keep the console
    readable is to redirect the stderr file descriptor briefly.
    """
    try:
        stderr_fd = sys.stderr.fileno()
        saved_fd = os.dup(stderr_fd)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
    except (AttributeError, OSError, ValueError):
        yield
        return

    try:
        os.dup2(devnull_fd, stderr_fd)
        yield
    finally:
        os.dup2(saved_fd, stderr_fd)
        os.close(saved_fd)
        os.close(devnull_fd)


def ensure_model(model_path: Path) -> Path:
    """Download the MediaPipe face landmarker model once into the cache."""
    model_path = Path(model_path).expanduser()
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(model_path.suffix + ".part")
    LOGGER.info("Downloading Face Landmarker model to %s", model_path)
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "focuslens"})
        with urllib.request.urlopen(request, timeout=120) as response:
            with tmp_path.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        if tmp_path.stat().st_size <= 1_000_000:
            raise RuntimeError("downloaded model looks too small")
        tmp_path.replace(model_path)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not obtain the Face Landmarker model at {model_path}. "
            f"Download it manually from {MODEL_URL} and pass --model-path. "
            f"Original error: {exc}"
        ) from exc
    return model_path


class FaceAnalyzer:
    """Thin wrapper around MediaPipe Tasks FaceLandmarker (video mode)."""

    def __init__(self, model_path: Path, max_width: int = 640) -> None:
        self.max_width = max_width
        resolved = ensure_model(model_path)
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        with _silence_native_stderr():
            self._landmarker = FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def close(self) -> None:
        with _silence_native_stderr():
            self._landmarker.close()

    def analyze(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceReading:
        if frame_bgr.shape[1] > self.max_width:
            scale = self.max_width / frame_bgr.shape[1]
            frame_bgr = cv2.resize(
                frame_bgr,
                (self.max_width, int(frame_bgr.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return FaceReading(face_present=False)

        landmarks = result.face_landmarks[0]
        height, width = frame_bgr.shape[:2]

        def points(indices: tuple[int, ...]) -> tuple[tuple[float, float], ...]:
            return tuple(
                (landmarks[i].x * width, landmarks[i].y * height) for i in indices
            )

        right = points(RIGHT_EYE)
        left = points(LEFT_EYE)
        ear = (eye_aspect_ratio(list(right)) + eye_aspect_ratio(list(left))) / 2.0

        yaw: float | None = None
        pitch: float | None = None
        if result.facial_transformation_matrixes:
            yaw, pitch = _euler_angles(result.facial_transformation_matrixes[0])

        return FaceReading(
            face_present=True,
            ear=ear,
            yaw=yaw,
            pitch=pitch,
            right_eye=right,
            left_eye=left,
        )

    @staticmethod
    def frame_for_analysis(frame_bgr: np.ndarray, max_width: int = 640):
        """Resize a wide frame once so coordinates used for drawing match."""
        if frame_bgr.shape[1] <= max_width:
            return frame_bgr
        scale = max_width / frame_bgr.shape[1]
        return cv2.resize(
            frame_bgr,
            (max_width, int(frame_bgr.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
