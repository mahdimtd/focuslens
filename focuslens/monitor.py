"""Camera capture loop, adaptive sampling and runtime status."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .alerts import AlertNotifier
from .config import Config
from .tracker import StareTracker, TrackerSnapshot
from .vision import FaceAnalyzer, FaceReading

LOGGER = logging.getLogger(__name__)

ALERT_FLASH_SECONDS = 10.0


@dataclass(frozen=True)
class MonitorSnapshot:
    state: str  # starting / looking / blink / eyes_closed / head_away / no_face
    stare_seconds: float = 0.0
    away_seconds: float = 0.0
    ear: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    alert_active: bool = False
    camera_unavailable: bool = False


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class Monitor:
    def __init__(
        self,
        config: Config,
        tracker: StareTracker,
        analyzer: FaceAnalyzer,
        notifier: AlertNotifier,
    ) -> None:
        self.config = config
        self.tracker = tracker
        self.analyzer = analyzer
        self.notifier = notifier

        self._paused = threading.Event()
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._snapshot = MonitorSnapshot(state="starting")
        self._alert_until = 0.0

    # -- control -----------------------------------------------------------
    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    def is_paused(self) -> bool:
        return self._paused.is_set()

    def stop(self) -> None:
        self._stopped.set()
        self._paused.set()

    def snapshot(self) -> MonitorSnapshot:
        with self._lock:
            return self._snapshot

    # -- main loop ---------------------------------------------------------
    def run(self, debug: bool = False) -> None:
        cap: cv2.VideoCapture | None = None
        next_open_at = 0.0
        was_paused = False
        last_face_seen = time.monotonic()
        camera_error_logged = False

        try:
            while not self._stopped.is_set():
                now = time.monotonic()

                if self._paused.is_set():
                    if cap is not None:
                        cap.release()
                        cap = None
                    if not was_paused:
                        LOGGER.info("Monitoring paused")
                        self._publish(MonitorSnapshot(state="starting"))
                        was_paused = True
                        self.tracker.suspend()
                    if debug:
                        self._debug_message(
                            "PAUSED — press p to resume, q to quit", 0.2
                        )
                    else:
                        time.sleep(0.25)
                    continue

                if was_paused:
                    LOGGER.info("Monitoring resumed")
                    self.tracker.resume(now)
                    last_face_seen = now
                    was_paused = False

                if cap is None:
                    if now < next_open_at:
                        time.sleep(min(0.5, next_open_at - now))
                        continue
                    cap = self._open_camera()
                    if cap is None:
                        if not camera_error_logged:
                            LOGGER.warning(
                                "Camera %s unavailable; retrying every %.0fs",
                                self.config.camera_index,
                                self.config.camera_retry_seconds,
                            )
                            camera_error_logged = True
                        self.tracker.suspend()
                        self._publish(
                            MonitorSnapshot(
                                state="camera_unavailable", camera_unavailable=True
                            )
                        )
                        next_open_at = (
                            time.monotonic() + self.config.camera_retry_seconds
                        )
                        if debug:
                            self._debug_message("Camera unavailable — retrying…", 0.5)
                        else:
                            time.sleep(0.5)
                        continue
                    camera_error_logged = False
                    LOGGER.info("Camera %s opened", self.config.camera_index)

                started = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    self.tracker.suspend()
                    if not camera_error_logged:
                        LOGGER.warning(
                            "Lost camera frame; retrying every %.0fs",
                            self.config.camera_retry_seconds,
                        )
                        camera_error_logged = True
                    self._publish(
                        MonitorSnapshot(
                            state="camera_unavailable", camera_unavailable=True
                        )
                    )
                    next_open_at = time.monotonic() + self.config.camera_retry_seconds
                    continue

                frame = FaceAnalyzer.frame_for_analysis(frame, self.analyzer.max_width)
                reading = self.analyzer.analyze(frame, time.monotonic_ns() // 1_000_000)
                now = time.monotonic()

                tracker_snapshot = self.tracker.update(
                    now,
                    face_present=reading.face_present,
                    eyes_closed=reading.eyes_closed(self.config.ear_threshold),
                    head_ok=reading.head_ok(self.config.head_angle_degrees),
                )

                if tracker_snapshot.alert_fired:
                    LOGGER.info(
                        "Stare limit reached (%0.f min); showing alert",
                        self.config.stare_minutes,
                    )
                    self.notifier.notify()
                    self._alert_until = now + ALERT_FLASH_SECONDS
                if tracker_snapshot.reset_fired:
                    LOGGER.info(
                        "User was away for %.0fs; stare timer reset",
                        self.config.break_seconds,
                    )

                if reading.face_present:
                    last_face_seen = now

                self._publish(
                    MonitorSnapshot(
                        state=tracker_snapshot.state,
                        stare_seconds=tracker_snapshot.stare_seconds,
                        away_seconds=tracker_snapshot.away_seconds,
                        ear=reading.ear,
                        yaw=reading.yaw,
                        pitch=reading.pitch,
                        alert_active=now < self._alert_until,
                    )
                )

                if debug:
                    self._draw_overlay(frame, reading, tracker_snapshot)
                    try:
                        cv2.imshow("FocusLens", frame)
                        key = cv2.waitKey(1) & 0xFF
                    except cv2.error:
                        LOGGER.error(
                            "Could not open the debug window (no display?). "
                            "Continuing headless."
                        )
                        debug = False
                        key = 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("p"):
                        self.pause()

                face_recent = (now - last_face_seen) <= self.config.idle_after_seconds
                interval = 1.0 / (
                    self.config.fps if face_recent else self.config.idle_fps
                )
                elapsed = time.monotonic() - started
                if elapsed < interval:
                    time.sleep(interval - elapsed)
        except KeyboardInterrupt:
            LOGGER.info("Interrupted")
        finally:
            if cap is not None:
                cap.release()
            if debug:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
            self.notifier.close()
            LOGGER.info("Monitoring stopped")

    # -- helpers -----------------------------------------------------------
    def _open_camera(self) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def _publish(self, snapshot: MonitorSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot

    def _debug_message(self, text: str, wait_seconds: float) -> None:
        canvas = np.zeros((240, 800, 3), dtype=np.uint8)
        cv2.putText(
            canvas,
            text,
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        try:
            cv2.imshow("FocusLens", canvas)
            key = cv2.waitKey(int(wait_seconds * 1000)) & 0xFF
        except cv2.error:
            time.sleep(wait_seconds)
            return
        if key == ord("q"):
            self.stop()
        elif key == ord("p"):
            self.resume()

    def _draw_overlay(
        self,
        frame: np.ndarray,
        reading: FaceReading,
        tracker_snapshot: TrackerSnapshot,
    ) -> None:
        for eye in (reading.right_eye, reading.left_eye):
            if not eye:
                continue
            for point in eye:
                cv2.circle(
                    frame,
                    (int(point[0]), int(point[1])),
                    2,
                    (0, 255, 0),
                    -1,
                )
            # Vertical EAR spans and the horizontal span.
            for a, b in ((1, 5), (2, 4), (0, 3)):
                pa = (int(eye[a][0]), int(eye[a][1]))
                pb = (int(eye[b][0]), int(eye[b][1]))
                cv2.line(frame, pa, pb, (0, 255, 255), 1)

        state = tracker_snapshot.state
        colors = {
            "looking": (80, 220, 80),
            "blink": (80, 220, 80),
            "eyes_closed": (0, 165, 255),
            "head_away": (0, 165, 255),
            "no_face": (0, 0, 255),
        }
        color = colors.get(state, (200, 200, 200))

        ear_text = f"{reading.ear:.3f}" if reading.ear is not None else "—"
        yaw_text = f"{reading.yaw:+.1f}" if reading.yaw is not None else "—"
        pitch_text = f"{reading.pitch:+.1f}" if reading.pitch is not None else "—"
        lines = [
            f"EAR {ear_text}   yaw {yaw_text}   pitch {pitch_text}",
            f"Stare {format_seconds(tracker_snapshot.stare_seconds)} / "
            f"{format_seconds(self.config.stare_seconds)}",
            f"Away {tracker_snapshot.away_seconds:4.1f}s / "
            f"{self.config.break_seconds:.0f}s",
            f"State: {state}",
        ]
        if time.monotonic() < self._alert_until:
            lines.append(">>> BREAK TIME <<<")

        y = 24
        for index, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color if index == 3 else (255, 255, 255),
                2 if index == 3 else 1,
                cv2.LINE_AA,
            )
            y += 22
        cv2.putText(
            frame,
            "q quit · p pause",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
