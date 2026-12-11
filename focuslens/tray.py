"""System tray icon (pystray) for the headless monitor."""

from __future__ import annotations

import logging
import os
import sys
import threading

from PIL import Image, ImageDraw

LOGGER = logging.getLogger(__name__)


def _prepare_tray_backend() -> None:
    """Prefer pystray's GTK backend, which supports context menus on Linux.

    ``pystray``'s Xorg backend can display an icon but has no menu support.
    Gtk 3's ``StatusIcon`` is understood by the Ubuntu AppIndicator extension
    (legacy tray enabled) and other XEmbed trays, so we make the system's
    PyGObject available to the virtualenv and pin the backend to GTK.
    """
    if sys.platform != "linux":
        return

    try:
        import gi  # noqa: F401

        os.environ.setdefault("PYSTRAY_BACKEND", "gtk")
        return
    except ImportError:
        pass

    candidates = [
        "/usr/lib/python3/dist-packages",
        f"/usr/lib/python3.{sys.version_info.minor}/dist-packages",
        "/usr/local/lib/python3/dist-packages",
    ]
    for candidate in candidates:
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.append(candidate)

    try:
        import gi  # noqa: F401
    except ImportError:
        return
    os.environ.setdefault("PYSTRAY_BACKEND", "gtk")


_prepare_tray_backend()

from pystray import Icon, Menu, MenuItem  # noqa: E402

from .monitor import Monitor, MonitorSnapshot, format_seconds  # noqa: E402

COLORS = {
    "looking": (46, 204, 113, 255),
    "blink": (46, 204, 113, 255),
    "eyes_closed": (243, 156, 18, 255),
    "head_away": (243, 156, 18, 255),
    "no_face": (243, 156, 18, 255),
    "camera_unavailable": (149, 165, 166, 255),
    "starting": (189, 195, 199, 255),
    "paused": (241, 196, 15, 255),
    "alert": (231, 76, 60, 255),
}


def _icon_image(color: tuple[int, int, int, int]) -> Image.Image:
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((6, 6, 58, 58), fill=color)
    draw.ellipse((20, 20, 44, 44), fill=(255, 255, 255, 255))
    return image


class TrayController:
    def __init__(self, monitor: Monitor) -> None:
        self.monitor = monitor
        self._stop_refresh = threading.Event()
        self._last_color: tuple[int, int, int, int] | None = None
        self._last_title: str | None = None
        self._last_menu_signature: tuple[object, ...] | None = None

        self._icon = Icon(
            "focuslens",
            _icon_image(COLORS["starting"]),
            "FocusLens",
            menu=Menu(
                MenuItem(self._status_line, None, enabled=False),
                Menu.SEPARATOR,
                MenuItem(self._toggle_label, self._toggle_pause),
                MenuItem("Quit", self._quit),
            ),
        )

    def run(self) -> None:
        refresher = threading.Thread(
            target=self._refresh_loop, name="focuslens-tray", daemon=True
        )
        refresher.start()
        try:
            self._icon.run()
        finally:
            self._stop_refresh.set()

    # -- tray callbacks ----------------------------------------------------
    def _status_line(self, _item=None) -> str:
        snapshot = self.monitor.snapshot()
        if self.monitor.is_paused():
            return "Paused"
        if snapshot.camera_unavailable:
            return "Camera unavailable"
        if snapshot.alert_active:
            return "🚨 Break time!"
        if snapshot.state in {"eyes_closed", "head_away", "no_face"}:
            break_seconds = self.monitor.config.break_seconds
            return f"Away {snapshot.away_seconds:.0f}s / {break_seconds:.0f}s"
        return (
            f"Staring {format_seconds(snapshot.stare_seconds)} / "
            f"{format_seconds(self.monitor.config.stare_seconds)}"
        )

    def _toggle_label(self, _item=None) -> str:
        return "Resume" if self.monitor.is_paused() else "Pause"

    def _toggle_pause(self, _icon=None, _item=None) -> None:
        if self.monitor.is_paused():
            self.monitor.resume()
        else:
            self.monitor.pause()
        self._refresh_menu()

    def _quit(self, _icon=None, _item=None) -> None:
        LOGGER.info("Quit requested from tray")
        self.monitor.stop()
        self._stop_refresh.set()
        self._icon.stop()

    # -- refresh -----------------------------------------------------------
    def _refresh_loop(self) -> None:
        while not self._stop_refresh.is_set():
            try:
                self._refresh()
            except Exception:  # noqa: BLE001 - keep the tray alive
                LOGGER.debug("Tray refresh failed", exc_info=True)
            self._stop_refresh.wait(1.0)

    def _refresh(self) -> None:
        snapshot = self.monitor.snapshot()
        paused = self.monitor.is_paused()

        if paused:
            color = COLORS["paused"]
        elif snapshot.alert_active:
            color = COLORS["alert"]
        elif snapshot.camera_unavailable:
            color = COLORS["camera_unavailable"]
        else:
            color = COLORS.get(snapshot.state, COLORS["starting"])

        if color != self._last_color:
            self._icon.icon = _icon_image(color)
            self._last_color = color

        title = self._title(snapshot, paused)
        if title != self._last_title:
            self._icon.title = title
            self._last_title = title

        menu_signature = (
            paused,
            snapshot.camera_unavailable,
            snapshot.alert_active,
            self._status_line(),
        )
        if menu_signature != self._last_menu_signature:
            self._last_menu_signature = menu_signature
            self._icon.update_menu()

    def _title(self, snapshot: MonitorSnapshot, paused: bool) -> str:
        if paused:
            return "FocusLens — paused"
        if snapshot.camera_unavailable:
            return "FocusLens — camera unavailable"
        if snapshot.alert_active:
            return "FocusLens — 🚨 break time"
        if snapshot.state in {"eyes_closed", "head_away", "no_face"}:
            return f"FocusLens — away {snapshot.away_seconds:.0f}s"
        return (
            "FocusLens — staring "
            f"{format_seconds(snapshot.stare_seconds)} / "
            f"{format_seconds(self.monitor.config.stare_seconds)}"
        )

    def _refresh_menu(self) -> None:
        try:
            self._icon.update_menu()
        except Exception:  # noqa: BLE001
            LOGGER.debug("Could not refresh tray menu", exc_info=True)
