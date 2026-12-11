"""Unit tests for the stare-timer state machine (stdlib unittest)."""

from __future__ import annotations

import unittest

from focuslens.tracker import StareTracker, TrackerSnapshot


def make_tracker(stare: float = 60.0, brk: float = 20.0) -> StareTracker:
    return StareTracker(
        stare_seconds=stare,
        break_seconds=brk,
        blink_ignore_seconds=1.0,
    )


def away_for(
    tracker: StareTracker,
    start: float,
    seconds: float,
    *,
    face_present: bool = True,
    eyes_closed: bool = False,
    head_ok: bool = True,
    step: float = 1.0,
) -> TrackerSnapshot:
    """Feed away samples one second apart and return the last snapshot."""
    snapshot = tracker.update(start, face_present, eyes_closed, head_ok)
    elapsed = step
    while elapsed <= seconds:
        snapshot = tracker.update(
            start + elapsed,
            face_present=face_present,
            eyes_closed=eyes_closed,
            head_ok=head_ok,
        )
        elapsed += step
    return snapshot


class TrackerTests(unittest.TestCase):
    def test_stare_accumulates_and_alerts(self) -> None:
        tracker = make_tracker(stare=5.0)
        tracker.update(0.0, True, False, True)
        for t in (1.0, 2.0, 3.0, 4.0):
            snapshot = tracker.update(t, True, False, True)
            self.assertFalse(snapshot.alert_fired)
        snapshot = tracker.update(5.0, True, False, True)
        self.assertTrue(snapshot.alert_fired)
        self.assertEqual(snapshot.stare_seconds, 0.0)

    def test_away_under_break_pauses_without_reset(self) -> None:
        tracker = make_tracker()
        for t in range(0, 31):
            tracker.update(float(t), True, False, True)
        self.assertAlmostEqual(tracker.stare, 30.0)

        snapshot = away_for(tracker, 31.0, 19.0, face_present=False)
        self.assertFalse(snapshot.reset_fired)
        self.assertAlmostEqual(snapshot.stare_seconds, 30.0)

        snapshot = tracker.update(51.0, True, False, True)  # back at the screen
        self.assertEqual(snapshot.state, "looking")
        self.assertFalse(snapshot.reset_fired)
        self.assertGreaterEqual(snapshot.stare_seconds, 30.0)

    def test_away_for_break_resets_stare(self) -> None:
        tracker = make_tracker()
        for t in range(0, 31):
            tracker.update(float(t), True, False, True)

        snapshot = away_for(tracker, 31.0, 20.0, face_present=False)
        self.assertTrue(snapshot.reset_fired)
        self.assertEqual(snapshot.stare_seconds, 0.0)

    def test_eyes_closed_for_break_resets(self) -> None:
        tracker = make_tracker()
        for t in range(0, 31):
            tracker.update(float(t), True, False, True)

        snapshot = away_for(tracker, 31.0, 20.0, eyes_closed=True)
        self.assertTrue(snapshot.reset_fired)
        self.assertEqual(snapshot.stare_seconds, 0.0)

    def test_short_blink_is_ignored(self) -> None:
        tracker = make_tracker()
        tracker.update(0.0, True, False, True)
        blink = tracker.update(0.2, True, True, True)
        self.assertEqual(blink.state, "blink")
        self.assertFalse(blink.reset_fired)

        back = tracker.update(0.4, True, False, True)
        self.assertEqual(back.state, "looking")
        self.assertEqual(back.away_seconds, 0.0)
        self.assertAlmostEqual(back.stare_seconds, 0.4)

    def test_head_away_counts_as_off_screen(self) -> None:
        tracker = make_tracker()
        tracker.update(0.0, True, False, True)
        tracker.update(1.0, True, False, True)
        snapshot = tracker.update(2.0, True, False, False)
        self.assertEqual(snapshot.state, "head_away")
        self.assertAlmostEqual(snapshot.stare_seconds, 1.0)

        snapshot = away_for(tracker, 3.0, 18.0, head_ok=False)
        self.assertFalse(snapshot.reset_fired)
        self.assertAlmostEqual(snapshot.stare_seconds, 1.0)

        snapshot = tracker.update(22.0, True, False, False)
        self.assertTrue(snapshot.reset_fired)
        self.assertEqual(snapshot.stare_seconds, 0.0)

    def test_suspend_does_not_count_gap(self) -> None:
        tracker = make_tracker()
        for t in range(0, 6):
            tracker.update(float(t), True, False, True)
        self.assertAlmostEqual(tracker.stare, 5.0)

        tracker.suspend()
        snapshot = tracker.update(100.0, True, False, True)
        self.assertAlmostEqual(snapshot.stare_seconds, 5.0)

    def test_long_sample_gap_is_not_counted(self) -> None:
        tracker = make_tracker()
        for t in range(0, 6):
            tracker.update(float(t), True, False, True)
        self.assertAlmostEqual(tracker.stare, 5.0)

        # e.g. laptop suspended for a minute
        snapshot = tracker.update(65.0, True, False, True)
        self.assertAlmostEqual(snapshot.stare_seconds, 5.0)

    def test_resume_skips_paused_gap(self) -> None:
        tracker = make_tracker()
        for t in range(0, 6):
            tracker.update(float(t), True, False, True)

        tracker.resume(500.0)
        snapshot = tracker.update(501.0, True, False, True)
        self.assertAlmostEqual(snapshot.stare_seconds, 6.0)


if __name__ == "__main__":
    unittest.main()
