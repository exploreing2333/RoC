"""Numeric query cadence must not change progress windows' physical duration."""

from types import SimpleNamespace

import numpy as np
import unittest

from event_trigger.engine.event_supervisor import ThreeEventDirectSession


def monitor(stride):
    return SimpleNamespace(
        model=SimpleNamespace(progress_stride=stride, _episode_progress_records=[]),
        _progress_consumed=0,
        semantic_version=0,
        _condition_summary=lambda: dict(
            committed_idx=0, current_subtask="current goal"
        ),
        _trend_identity=None,
        _trend_source=None,
        _trend_start=0,
        _trend_raw=[],
        _trend_smooth=[],
        _trend_streaks={},
        _trend_latched=set(),
        _trend_last_reviewed_chunk={},
        _chunk_serial=1,
    )


def observe(session, source, progress):
    session.model._episode_progress_records.append(
        dict(
            committed_idx=0,
            current_subtask="current goal",
            env_step=source,
            local_progress=progress,
        )
    )
    return ThreeEventDirectSession._progress_event(session)


def feed(session, sources, progress):
    events = []
    for source in sources:
        event = observe(
            session, source, progress(source) if callable(progress) else progress
        )
        if event is not None:
            events.append(event)
    return events


class ProgressStrideEventTests(unittest.TestCase):
    def test_stage_age_uses_source_frames(self):
        cases = [
            (1, 0, 0.98, 64, "HIGH_NO_TRANSITION_REVIEW"),
            (1, 0, 0.02, 96, "STARTUP_LOW_REVIEW"),
            (1, 300, 0.98, 64, "HIGH_NO_TRANSITION_REVIEW"),
            (1, 300, 0.02, 96, "STARTUP_LOW_REVIEW"),
            (2, 0, 0.98, 64, "HIGH_NO_TRANSITION_REVIEW"),
            (2, 0, 0.02, 96, "STARTUP_LOW_REVIEW"),
            (2, 300, 0.98, 64, "HIGH_NO_TRANSITION_REVIEW"),
            (2, 300, 0.02, 96, "STARTUP_LOW_REVIEW"),
        ]
        for stride, start, progress, age, kind in cases:
            with self.subTest(
                stride=stride, start=start, progress=progress, age=age, kind=kind
            ):
                session = monitor(stride)
                assert feed(session, range(start, start + age, stride), progress) == []
                event = observe(session, start + age, progress)
                assert event["type"] == kind
                assert event["evidence"]["stage_age"] == age
                assert event["evidence"]["source_obs_id"] == start + age
                assert not event["evidence"]["persistent_recheck"]

    def test_stagnation_requires_full_window_and_persistence(self):
        cases = [
            (1, 103),
            (2, 104),
        ]
        for stride, trigger in cases:
            with self.subTest(stride=stride, trigger=trigger):
                session = monitor(stride)
                assert feed(session, range(0, trigger, stride), 0.22) == []
                event = observe(session, trigger, 0.22)
                assert event["type"] == "PROGRESS_STAGNATION_REVIEW"
                assert event["evidence"]["stage_age"] == trigger
                assert event["evidence"]["progress_window_ack_count"] == 64
                assert event["evidence"]["progress_window_sample_count"] == 64 // stride
                assert len(session._trend_raw) == trigger // stride + 1
                assert len(session.model._episode_progress_records) == len(
                    session._trend_raw
                )

    def test_decline_persistence_is_eight_source_frames(self):
        cases = [
            (1, 51),
            (2, 52),
        ]
        for stride, trigger in cases:
            with self.subTest(stride=stride, trigger=trigger):
                session = monitor(stride)
                assert (
                    feed(
                        session,
                        range(0, 44 + stride, stride),
                        lambda source: 0.8 if source < 40 else 0.65,
                    )
                    == []
                )
                assert session._trend_streaks["PROGRESS_DECLINE"] == 1
                assert feed(session, range(44 + stride, trigger, stride), 0.65) == []
                event = observe(session, trigger, 0.65)
                assert event["type"] == "PROGRESS_DECLINE_REVIEW"
                assert event["evidence"]["source_obs_id"] == trigger
                self.assertAlmostEqual(event["evidence"]["drawdown"], 0.15)

    def test_stride2_smoothing_uses_only_real_samples_in_eight_frame_window(self):
        session = monitor(2)
        assert feed(session, range(0, 8, 2), lambda source: 0.1 + source / 20) == []
        assert session._trend_smooth == []
        assert observe(session, 8, 0.5) is None
        np.testing.assert_allclose(session._trend_raw, [0.1, 0.2, 0.3, 0.4, 0.5])
        np.testing.assert_allclose(
            session._trend_smooth, [np.median([0.2, 0.3, 0.4, 0.5])]
        )

    def test_high_window_remains_thirty_two_source_frames(self):
        cases = [
            (1, 75),
            (2, 74),
        ]
        for stride, trigger in cases:
            with self.subTest(stride=stride, trigger=trigger):
                session = monitor(stride)
                assert (
                    feed(
                        session,
                        range(0, trigger, stride),
                        lambda source: 0.4 if source < 40 else 0.98,
                    )
                    == []
                )
                event = observe(session, trigger, 0.98)
                assert event["type"] == "HIGH_NO_TRANSITION_REVIEW"
                # At stride2 the last low smoothed observation is at 42 and leaves
                # [source - 31, source] at 74. No observation is invented at frame 43.
                assert event["evidence"]["source_obs_id"] == trigger

    def test_stagnation_window_expires_in_sixty_four_source_frames(self):
        cases = [
            (1,),
            (2,),
        ]
        for (stride,) in cases:
            with self.subTest(stride=stride):
                session = monitor(stride)
                assert (
                    feed(
                        session,
                        range(0, 154, stride),
                        lambda source: 0.2 if source < 80 else 0.5,
                    )
                    == []
                )
                event = observe(session, 154, 0.5)
                assert event["type"] == "PROGRESS_STAGNATION_REVIEW"
                assert event["evidence"]["progress_span"] == 0
                assert event["evidence"]["progress_gain"] == 0

    def test_slow_advancement_is_not_stagnation(self):
        cases = [
            (1,),
            (2,),
        ]
        for (stride,) in cases:
            with self.subTest(stride=stride):
                session = monitor(stride)
                # Span is below .08, but gain across the 16-frame ends exceeds .01.
                assert (
                    feed(
                        session,
                        range(0, 160, stride),
                        lambda source: 0.2 + 0.001 * source,
                    )
                    == []
                )

    def test_real_gap_clears_history_and_latch_but_preserves_stage_age(self):
        cases = [
            (1, 118),
            (2, 120),
        ]
        for stride, trigger in cases:
            with self.subTest(stride=stride, trigger=trigger):
                session = monitor(stride)
                assert len(feed(session, range(0, 65, stride), 0.98)) == 1
                assert observe(session, 80, 0.98) is None
                assert session._trend_raw == [0.98]
                assert session._trend_smooth == []
                assert session._trend_streaks == {}
                assert session._trend_latched == set()
                assert session._trend_review_evidence == {}
                assert session._trend_start == 0
                assert feed(session, range(80 + stride, trigger, stride), 0.98) == []
                event = observe(session, trigger, 0.98)
                assert event["type"] == "HIGH_NO_TRANSITION_REVIEW"
                assert event["evidence"]["stage_age"] == trigger
                assert not event["evidence"]["persistent_recheck"]

    def test_missing_scheduled_sample_breaks_decline_evidence(self):
        cases = [
            (1,),
            (2,),
        ]
        for (stride,) in cases:
            with self.subTest(stride=stride):
                session = monitor(stride)
                assert (
                    feed(
                        session,
                        range(0, 50, stride),
                        lambda source: 0.8 if source < 40 else 0.65,
                    )
                    == []
                )
                assert session._trend_streaks["PROGRESS_DECLINE"] > 0
                # Skip scheduled queries before 54; old peaks/streaks cannot cross the gap.
                assert feed(session, range(54, 100, stride), 0.65) == []
                assert session._trend_streaks["PROGRESS_DECLINE"] == 0
                assert max(session._trend_raw) == 0.65

    def test_continuity_uses_configured_cadence_not_observed_gap(self):
        cases = [
            (1,),
            (2,),
        ]
        for (stride,) in cases:
            with self.subTest(stride=stride):
                session = monitor(stride)
                assert feed(session, range(0, 200, stride * 2), 0.98) == []
                assert session._trend_raw == [0.98]
                assert session._trend_smooth == []

    def test_persistent_review_waits_ninety_six_physical_frames(self):
        cases = [
            (1, 0.22),
            (1, 0.98),
            (2, 0.22),
            (2, 0.98),
        ]
        for stride, progress in cases:
            with self.subTest(stride=stride, progress=progress):
                session = monitor(stride)
                first = feed(session, range(0, 106, stride), progress)
                assert len(first) == 1
                source = first[0]["evidence"]["source_obs_id"]
                raw_count = len(session._trend_raw)
                for _ in range(10):
                    session._chunk_serial += 1
                    assert ThreeEventDirectSession._progress_event(session) is None
                assert len(session._trend_raw) == raw_count
                next_source = session._trend_source + stride
                assert (
                    feed(session, range(next_source, source + 96, stride), progress)
                    == []
                )
                event = observe(session, source + 96, progress)
                assert event["type"] == first[0]["type"]
                assert event["evidence"]["persistent_recheck"]
                assert (
                    event["evidence"]["recheck_reason"]
                    == "continued_execution_without_resolution"
                )

    def test_decline_peak_expires_after_sixty_four_source_frames(self):
        cases = [
            (1, 107),
            (2, 106),
        ]
        for stride, expiry in cases:
            with self.subTest(stride=stride, expiry=expiry):
                session = monitor(stride)
                events = feed(
                    session,
                    range(0, expiry, stride),
                    lambda source: 0.8 if source < 40 else 0.65,
                )
                assert len(events) == 1
                assert "PROGRESS_DECLINE" in session._trend_latched
                assert observe(session, expiry, 0.65) is None
                assert session._trend_streaks["PROGRESS_DECLINE"] == 0
                assert "PROGRESS_DECLINE" not in session._trend_latched

    def test_semantic_change_restarts_stage_age_even_with_same_text(self):
        cases = [
            (1,),
            (2,),
        ]
        for (stride,) in cases:
            with self.subTest(stride=stride):
                session = monitor(stride)
                assert len(feed(session, range(0, 65, stride), 0.98)) == 1
                session.semantic_version += 1
                start = session._trend_source + stride
                assert feed(session, range(start, start + 64, stride), 0.98) == []
                event = observe(session, start + 64, 0.98)
                assert event["type"] == "HIGH_NO_TRANSITION_REVIEW"
                assert event["evidence"]["stage_age"] == 64
                assert not event["evidence"]["persistent_recheck"]


if __name__ == "__main__":
    unittest.main()
