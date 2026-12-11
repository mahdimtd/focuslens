"""Application entry point and wiring."""

from __future__ import annotations

import logging
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

from .alerts import AlertNotifier
from .config import (
    APP_NAME,
    Config,
    build_parser,
    config_from_args,
    config_to_toml,
    install_autostart,
    uninstall_autostart,
)
from .monitor import Monitor
from .tracker import StareTracker
from .vision import FaceAnalyzer

LOGGER = logging.getLogger(__name__)


def _setup_logging(config: Config, debug: bool) -> None:
    config.log_path.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    file_handler = RotatingFileHandler(
        config.log_path, maxBytes=1_000_000, backupCount=2, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    root.addHandler(console)


def _print_config(config: Config) -> None:
    print(config_to_toml(config), end="")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.install_autostart and args.uninstall_autostart:
        parser.error("--install-autostart and --uninstall-autostart are exclusive")

    if args.install_autostart:
        path = install_autostart()
        print(f"Installed autostart entry: {path}")
        return 0
    if args.uninstall_autostart:
        if uninstall_autostart():
            print("Removed autostart entry.")
        else:
            print("No autostart entry found.")
        return 0

    try:
        config = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
        return 2  # unreachable; parser.error exits

    _setup_logging(config, args.debug)

    if args.print_config:
        _print_config(config)
        return 0

    LOGGER.info(
        "%s starting (stare %.1f min, break %.0fs, ear %.2f, head %.0f°)",
        APP_NAME,
        config.stare_minutes,
        config.break_seconds,
        config.ear_threshold,
        config.head_angle_degrees,
    )

    try:
        analyzer = FaceAnalyzer(config.model_path)
    except Exception as exc:  # noqa: BLE001 - model/download or native init errors
        LOGGER.exception("Failed to initialise the face analyzer")
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tracker = StareTracker(
        stare_seconds=config.stare_seconds,
        break_seconds=config.break_seconds,
        blink_ignore_seconds=config.blink_ignore_seconds,
    )
    notifier = AlertNotifier(timeout_seconds=config.alert_timeout_seconds)
    monitor = Monitor(config, tracker, analyzer, notifier)

    try:
        if args.debug:
            monitor.run(debug=True)
        elif args.no_tray:
            _run_headless(monitor)
        else:
            _run_with_tray(monitor)
    finally:
        analyzer.close()

    return 0


def _run_headless(monitor: Monitor) -> None:
    LOGGER.info("Running headless (no tray). Press Ctrl+C to stop.")
    monitor.run(debug=False)


def _run_with_tray(monitor: Monitor) -> None:
    try:
        from .tray import TrayController
    except Exception as exc:  # noqa: BLE001 - pystray can fail without a tray
        LOGGER.warning("System tray unavailable (%s); running headless instead", exc)
        _run_headless(monitor)
        return

    try:
        tray = TrayController(monitor)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning(
            "Could not create the tray icon (%s); running headless instead", exc
        )
        _run_headless(monitor)
        return

    worker = threading.Thread(
        target=monitor.run,
        kwargs={"debug": False},
        name="focuslens-monitor",
        daemon=True,
    )
    worker.start()
    try:
        tray.run()
    except KeyboardInterrupt:
        monitor.stop()
    except Exception as exc:  # noqa: BLE001 - keep the monitor running
        LOGGER.warning(
            "Tray icon failed (%s); continuing headless. "
            "Quit with Ctrl+C or `pkill -f focuslens`.",
            exc,
        )
        try:
            while worker.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        monitor.stop()
        worker.join(timeout=3)


if __name__ == "__main__":
    raise SystemExit(main())
