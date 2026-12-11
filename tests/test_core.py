"""Unit tests for EAR math and config loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from focuslens.config import build_parser, config_from_args, load_config
from focuslens.vision import _euler_angles, eye_aspect_ratio

OPEN_EYE = [(0.0, 0.0), (2.0, -2.0), (8.0, -2.0), (10.0, 0.0), (8.0, 2.0), (2.0, 2.0)]
CLOSED_EYE = [
    (0.0, 0.0),
    (2.0, -0.5),
    (8.0, -0.5),
    (10.0, 0.0),
    (8.0, 0.5),
    (2.0, 0.5),
]


class EarTests(unittest.TestCase):
    def test_open_eye(self) -> None:
        self.assertAlmostEqual(eye_aspect_ratio(OPEN_EYE), 0.4)

    def test_closed_eye(self) -> None:
        self.assertAlmostEqual(eye_aspect_ratio(CLOSED_EYE), 0.1)

    def test_degenerate_eye(self) -> None:
        points = [(0.0, 0.0)] * 6
        self.assertEqual(eye_aspect_ratio(points), 0.0)


class HeadPoseTests(unittest.TestCase):
    @staticmethod
    def _rotation(axis: str, degrees: float) -> np.ndarray:
        radians = np.radians(degrees)
        cos, sin = np.cos(radians), np.sin(radians)
        if axis == "x":
            return np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])
        if axis == "y":
            return np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]])
        return np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])

    def _matrix(self, axis: str, degrees: float) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = self._rotation(axis, degrees)
        return matrix

    def test_frontal_face(self) -> None:
        yaw, pitch = _euler_angles(np.eye(4))
        self.assertAlmostEqual(yaw, 0.0)
        self.assertAlmostEqual(pitch, 0.0)

    def test_yaw_about_vertical_axis(self) -> None:
        yaw, pitch = _euler_angles(self._matrix("y", 30.0))
        self.assertAlmostEqual(yaw, 30.0, places=3)
        self.assertAlmostEqual(pitch, 0.0, places=3)

    def test_pitch_about_horizontal_axis(self) -> None:
        yaw, pitch = _euler_angles(self._matrix("x", -20.0))
        self.assertAlmostEqual(pitch, -20.0, places=3)
        self.assertAlmostEqual(yaw, 0.0, places=3)


class ConfigTests(unittest.TestCase):
    def test_defaults(self) -> None:
        cfg = load_config(Path("/nonexistent/focuslens.toml"))
        self.assertEqual(cfg.stare_minutes, 20.0)
        self.assertEqual(cfg.break_seconds, 20.0)

    def test_file_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                "stare_minutes = 30\nbreak_seconds = 15\n", encoding="utf-8"
            )
            cfg = load_config(path)
            self.assertEqual(cfg.stare_minutes, 30.0)
            self.assertEqual(cfg.break_seconds, 15.0)

            args = build_parser().parse_args(
                ["--config", str(path), "--stare-minutes", "1.5"]
            )
            merged = config_from_args(args)
            self.assertEqual(merged.stare_minutes, 1.5)
            self.assertEqual(merged.break_seconds, 15.0)

    def test_unknown_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("nonsense = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
