"""The 20-minute stare timer state machine.

Rules (confirmed with the user):

* The stare timer counts only while the user is actually looking at the screen.
* Brief blanks (blinks) shorter than ``blink_ignore_seconds`` are ignored.
* Any other off-screen period (eyes closed, looking away, face missing)
  pauses the timer but does not reset it.
* A *continuous* off-screen period of ``break_seconds`` (20 s) resets the
  stare timer to zero.
* When the stare timer reaches ``stare_seconds`` (20 min), an alert is
  emitted and the timer immediately restarts from zero.
"""

from __future__ import annotations

from dataclasses import dataclass

# Sample gaps longer than this usually mean the laptop was suspended or the
# process was frozen; that time must not count as staring or as a break.
MAX_SAMPLE_GAP_SECONDS = 5.0


@dataclass(frozen=True)
class TrackerSnapshot:
    state: str  # looking / blink / eyes_closed / head_away / no_face
    stare_seconds: float
    away_seconds: float
    alert_fired: bool = False
    reset_fired: bool = False


class StareTracker:
    def __init__(
        self,
        stare_seconds: float,
        break_seconds: float,
        blink_ignore_seconds: float,
    ) -> None:
        self.stare_seconds = stare_seconds
        self.break_seconds = break_seconds
        self.blink_ignore_seconds = blink_ignore_seconds

        self._stare = 0.0
        self._last_ts: float | None = None
        self._away_since: float | None = None
        self._eyes_closed_since: float | None = None

    @property
    def stare(self) -> float:
        return self._stare

    def update(
        self,
        ts: float,
        face_present: bool,
        eyes_closed: bool,
        head_ok: bool,
    ) -> TrackerSnapshot:
        """Feed one observation. Times are monotonic seconds."""
        if self._last_ts is None:
            dt = 0.0
        else:
            dt = max(0.0, ts - self._last_ts)
            if dt > MAX_SAMPLE_GAP_SECONDS:
                dt = 0.0
                self._eyes_closed_since = None
                self._away_since = None
        self._last_ts = ts

        if eyes_closed:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = ts
        else:
            self._eyes_closed_since = None

        # Classify the current instant.
        away_start: float | None = None
        if not face_present:
            state = "no_face"
            looking = False
            away_start = ts
        elif not head_ok:
            state = "head_away"
            looking = False
            away_start = ts
        elif (
            eyes_closed
            and self._eyes_closed_since is not None
            and ts - self._eyes_closed_since >= self.blink_ignore_seconds
        ):
            state = "eyes_closed"
            looking = False
            # Count the whole closure, including the blink-grace period.
            away_start = self._eyes_closed_since
        elif eyes_closed:
            state = "blink"
            looking = True
        else:
            state = "looking"
            looking = True

        reset_fired = False
        if looking:
            self._away_since = None
            self._stare += dt
        else:
            if self._away_since is None:
                self._away_since = away_start if away_start is not None else ts
            if ts - self._away_since >= self.break_seconds:
                if self._stare > 0.0:
                    reset_fired = True
                self._stare = 0.0
                # Keep _away_since: further updates during this break are no-ops.

        alert_fired = False
        if self._stare >= self.stare_seconds:
            alert_fired = True
            self._stare = 0.0
            self._away_since = None

        away_seconds = (
            max(0.0, ts - self._away_since) if self._away_since is not None else 0.0
        )
        return TrackerSnapshot(
            state=state,
            stare_seconds=self._stare,
            away_seconds=away_seconds,
            alert_fired=alert_fired,
            reset_fired=reset_fired,
        )

    def resume(self, ts: float) -> None:
        """Resume after a pause without counting the paused gap as time."""
        self._last_ts = ts
        self._eyes_closed_since = None
        self._away_since = None

    def suspend(self) -> None:
        """Drop time anchors (camera lost) but keep the accumulated stare time."""
        self._last_ts = None
        self._eyes_closed_since = None
        self._away_since = None
