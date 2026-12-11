"""Break alerts: an empty sound hook plus a non-blocking zenity popup."""

from __future__ import annotations

import logging
import shutil
import subprocess

LOGGER = logging.getLogger(__name__)

ALERT_TITLE = "🚨 Time for an Eye Break"
ALERT_MESSAGE = (
    "You’ve been looking at the screen for over 20 minutes. "
    "Rest your eyes by looking away for 20 seconds."
)


def play_alert_sound() -> None:
    """Sound hook, intentionally empty for now.

    The user will add a sound here later. Example implementations:

        subprocess.Popen(["pw-play", "/path/to/alert.wav"])

    or, portably:

        from pathlib import Path
        import shutil
        player = shutil.which("paplay") or shutil.which("aplay")
        if player:
            subprocess.Popen([player, str(Path("/path/to/alert.wav"))])
    """


class AlertNotifier:
    """Shows the alert popup without blocking the monitoring loop."""

    def __init__(
        self,
        title: str = ALERT_TITLE,
        message: str = ALERT_MESSAGE,
        timeout_seconds: float = 0.0,
    ) -> None:
        self.title = title
        self.message = message
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[bytes] | None = None

    def notify(self) -> None:
        play_alert_sound()

        zenity = shutil.which("zenity")
        if zenity is None:
            LOGGER.warning(
                "zenity is not installed; skipping the popup. "
                "Install it with your package manager (e.g. `sudo apt install zenity`)."
            )
            return

        self._dismiss_previous()

        command = [
            zenity,
            "--warning",
            "--title",
            self.title,
            "--text",
            self.message,
            "--ok-label",
            "OK",
        ]
        if self.timeout_seconds > 0:
            command += ["--timeout", str(int(self.timeout_seconds))]

        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            LOGGER.info("Alert popup shown")
        except OSError as exc:
            LOGGER.warning("Could not launch zenity: %s", exc)

    def _dismiss_previous(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    def close(self) -> None:
        self._dismiss_previous()
