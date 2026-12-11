"""Configuration loading and CLI argument handling for FocusLens."""

from __future__ import annotations

import argparse
import os
import sys
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

APP_NAME = "focuslens"

CONFIG_HOME = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))

DEFAULT_CONFIG_PATH = CONFIG_HOME / APP_NAME / "config.toml"
DEFAULT_CACHE_DIR = CACHE_HOME / APP_NAME
DEFAULT_MODEL_PATH = DEFAULT_CACHE_DIR / "face_landmarker.task"
DEFAULT_LOG_PATH = DEFAULT_CACHE_DIR / "focuslens.log"
AUTOSTART_PATH = CONFIG_HOME / "autostart" / f"{APP_NAME}.desktop"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    """Runtime settings. All durations are in seconds unless stated otherwise."""

    # Core rules
    stare_minutes: float = 20.0
    break_seconds: float = 20.0
    blink_ignore_seconds: float = 1.0

    # Detection thresholds
    ear_threshold: float = 0.20
    head_angle_degrees: float = 25.0

    # Sampling (adaptive, to keep laptop CPU/battery use low)
    fps: float = 5.0
    idle_fps: float = 1.5
    idle_after_seconds: float = 5.0

    # Camera
    camera_index: int = 0
    camera_retry_seconds: float = 15.0

    # Model / storage
    model_path: Path = DEFAULT_MODEL_PATH
    log_path: Path = DEFAULT_LOG_PATH

    # Alert popup (0 = keep the zenity window open until dismissed)
    alert_timeout_seconds: float = 0.0

    @property
    def stare_seconds(self) -> float:
        return self.stare_minutes * 60.0


def _coerce(cur: Any, value: Any) -> Any:
    """Convert a TOML value to the type of its dataclass default."""
    if isinstance(cur, Path):
        return Path(str(value)).expanduser()
    if isinstance(cur, bool):
        return bool(value)
    if isinstance(cur, int) and not isinstance(cur, bool):
        return int(value)
    if isinstance(cur, float):
        return float(value)
    if isinstance(cur, str):
        return str(value)
    return value


def load_config(path: Path | None = None) -> Config:
    """Load config from TOML, falling back to defaults when the file is absent."""
    config_path = Path(path).expanduser() if path else DEFAULT_CONFIG_PATH
    cfg = Config()
    if not config_path.exists():
        return cfg

    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Could not read config {config_path}: {exc}") from exc

    known = {f.name: f for f in fields(Config)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in {config_path}: {', '.join(unknown)}"
        )

    updates: dict[str, Any] = {}
    for key, value in raw.items():
        default = getattr(cfg, key)
        updates[key] = _coerce(default, value)

    return replace(cfg, **updates)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description=(
            "Watch the webcam and remind you to rest your eyes after "
            "20 minutes of continuous screen staring."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to config TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show an OpenCV preview with landmarks, EAR and head pose.",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Run headless without a system tray icon.",
    )
    parser.add_argument(
        "--stare-minutes",
        type=float,
        default=None,
        help="Minutes of staring before the alert (default: 20).",
    )
    parser.add_argument(
        "--break-seconds",
        type=float,
        default=None,
        help="Seconds away/closed that reset the timer (default: 20).",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=None,
        help="EAR below this value counts as eyes closed (default: 0.20).",
    )
    parser.add_argument(
        "--head-angle",
        type=float,
        default=None,
        help="Max yaw/pitch in degrees before looking away (default: 25).",
    )
    parser.add_argument(
        "--blink-seconds",
        type=float,
        default=None,
        help="Closures shorter than this are ignored as blinks (default: 1.0).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Sampling rate while a face is visible (default: 5).",
    )
    parser.add_argument(
        "--idle-fps",
        type=float,
        default=None,
        help="Sampling rate when no face is visible (default: 1.5).",
    )
    parser.add_argument(
        "--idle-after-seconds",
        type=float,
        default=None,
        help="Seconds without a face before dropping to idle FPS (default: 5).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Webcam index passed to OpenCV (default: 0).",
    )
    parser.add_argument(
        "--camera-retry-seconds",
        type=float,
        default=None,
        help="Retry delay when the camera is busy/missing (default: 15).",
    )
    parser.add_argument(
        "--alert-timeout-seconds",
        type=float,
        default=None,
        help="Auto-dismiss the zenity popup after N seconds (0 = never).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help=f"MediaPipe face landmarker model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--install-autostart",
        action="store_true",
        help="Install an XDG autostart entry so FocusLens starts at login.",
    )
    parser.add_argument(
        "--uninstall-autostart",
        action="store_true",
        help="Remove the XDG autostart entry.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the effective config (TOML) and exit.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    """Merge config file values with CLI overrides."""
    cfg = load_config(args.config)

    overrides: dict[str, Any] = {}
    if args.stare_minutes is not None:
        overrides["stare_minutes"] = args.stare_minutes
    if args.break_seconds is not None:
        overrides["break_seconds"] = args.break_seconds
    if args.ear_threshold is not None:
        overrides["ear_threshold"] = args.ear_threshold
    if args.head_angle is not None:
        overrides["head_angle_degrees"] = args.head_angle
    if args.blink_seconds is not None:
        overrides["blink_ignore_seconds"] = args.blink_seconds
    if args.fps is not None:
        overrides["fps"] = args.fps
    if args.idle_fps is not None:
        overrides["idle_fps"] = args.idle_fps
    if args.idle_after_seconds is not None:
        overrides["idle_after_seconds"] = args.idle_after_seconds
    if args.camera is not None:
        overrides["camera_index"] = args.camera
    if args.camera_retry_seconds is not None:
        overrides["camera_retry_seconds"] = args.camera_retry_seconds
    if args.alert_timeout_seconds is not None:
        overrides["alert_timeout_seconds"] = args.alert_timeout_seconds
    if args.model_path is not None:
        overrides["model_path"] = Path(args.model_path).expanduser()

    cfg = replace(cfg, **overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    checks = [
        ("stare_minutes", cfg.stare_minutes > 0),
        ("break_seconds", cfg.break_seconds > 0),
        ("blink_ignore_seconds", cfg.blink_ignore_seconds >= 0),
        ("ear_threshold", 0.0 < cfg.ear_threshold < 1.0),
        ("head_angle_degrees", 0.0 < cfg.head_angle_degrees <= 90.0),
        ("fps", cfg.fps > 0),
        ("idle_fps", cfg.idle_fps > 0),
        ("idle_after_seconds", cfg.idle_after_seconds >= 0),
        ("camera_index", cfg.camera_index >= 0),
        ("camera_retry_seconds", cfg.camera_retry_seconds > 0),
        ("alert_timeout_seconds", cfg.alert_timeout_seconds >= 0),
    ]
    for name, ok in checks:
        if not ok:
            raise ValueError(f"Invalid value for {name}: {getattr(cfg, name)}")


def config_to_toml(cfg: Config) -> str:
    """Serialise the effective config for --print-config."""
    lines = []
    for f in fields(Config):
        value = getattr(cfg, f.name)
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, bool):
            repr_value = "true" if value else "false"
        elif isinstance(value, str):
            repr_value = f'"{value}"'
        else:
            repr_value = repr(value)
        lines.append(f"{f.name} = {repr_value}")
    return "\n".join(lines) + "\n"


def install_autostart() -> Path:
    """Write an XDG autostart entry that launches FocusLens at login."""
    executor = f"{_desktop_quote(sys.executable)} -m {APP_NAME}"
    content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=FocusLens\n"
        "Comment=Reminds you to rest your eyes during long screen sessions\n"
        f"Exec={executor}\n"
        f"Path={PROJECT_ROOT}\n"
        "Terminal=false\n"
        "X-GNOME-Autostart-enabled=true\n"
    )
    AUTOSTART_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUTOSTART_PATH.write_text(content, encoding="utf-8")
    return AUTOSTART_PATH


def _desktop_quote(value: str) -> str:
    """Quote a single Exec argument following the Desktop Entry spec."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("`", "\\`")
        .replace("$", "\\$")
    )
    return f'"{escaped}"'


def uninstall_autostart() -> bool:
    if AUTOSTART_PATH.exists():
        AUTOSTART_PATH.unlink()
        return True
    return False
