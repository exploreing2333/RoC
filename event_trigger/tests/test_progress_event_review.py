"""Progress evidence stays reviewable when a stable grasp event coincides."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from event_trigger.engine.event_supervisor import ThreeEventDirectSession


def monitor(values):
    rows = [
        dict(
            committed_idx=0,
            current_subtask="current goal",
            env_step=i,
            local_progress=float(v),
        )
        for (i, v) in enumerate(values)
    ]
    return SimpleNamespace(
        model=SimpleNamespace(_episode_progress_records=rows),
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


class ProgressEventReviewTests(unittest.TestCase):
    def test_stagnation_ignores_new_chunk_but_rechecks_persistent_executed_failure(
        self,
    ):
        session = monitor([0.22] * 104)
        event = ThreeEventDirectSession._progress_event(session)
        self.assertEqual(event["type"], "PROGRESS_STAGNATION_REVIEW")
        self.assertEqual(event["evidence"]["progress_window_ack_count"], 64)
        self.assertFalse(event["evidence"]["persistent_recheck"])
        for i in range(104, 110):
            session.model._episode_progress_records.append(
                dict(
                    committed_idx=0,
                    current_subtask="current goal",
                    env_step=i,
                    local_progress=0.22,
                )
            )
        self.assertIsNone(ThreeEventDirectSession._progress_event(session))
        session._chunk_serial = 2
        session.model._episode_progress_records.append(
            dict(
                committed_idx=0,
                current_subtask="current goal",
                env_step=110,
                local_progress=0.22,
            )
        )
        event = ThreeEventDirectSession._progress_event(session)
        self.assertIsNone(event)
        for i in range(111, 200):
            session.model._episode_progress_records.append(
                dict(
                    committed_idx=0,
                    current_subtask="current goal",
                    env_step=i,
                    local_progress=0.22,
                )
            )
        event = ThreeEventDirectSession._progress_event(session)
        self.assertTrue(event["evidence"]["persistent_recheck"])
        self.assertEqual(
            event["evidence"]["recheck_reason"],
            "continued_execution_without_resolution",
        )

    def test_decline_rechecks_worsening_before_persistence_window(self):
        session = monitor([0.8] * 40 + [0.65] * 24)
        first = ThreeEventDirectSession._progress_event(session)
        self.assertEqual(first["type"], "PROGRESS_DECLINE_REVIEW")
        for i in range(64, 80):
            session.model._episode_progress_records.append(
                dict(
                    committed_idx=0,
                    current_subtask="current goal",
                    env_step=i,
                    local_progress=0.5,
                )
            )
        event = ThreeEventDirectSession._progress_event(session)
        self.assertEqual(event["evidence"]["recheck_reason"], "worsened")

    def test_advancing_middle_progress_does_not_trigger_stagnation(self):
        session = monitor(np.linspace(0.1, 0.9, 160))
        self.assertIsNone(ThreeEventDirectSession._progress_event(session))

    def test_primary_grasp_preserves_independent_progress_evidence_and_trigger_order(
        self,
    ):
        grasp = dict(
            type="PRE_GRASP_TREND_REVIEW",
            layer="ACTION",
            evidence=dict(trends=[dict(arm="left")]),
        )
        progress = dict(
            type="PROGRESS_STAGNATION_REVIEW",
            layer="SUBTASK",
            evidence=dict(progress_gain=0.001),
        )
        session = SimpleNamespace(
            owner="system0",
            model=SimpleNamespace(pending_actions=[1]),
            _submission_event=Mock(return_value=None),
            _operation_event=Mock(return_value=grasp),
            _progress_event=Mock(return_value=progress),
        )
        originals = deepcopy((grasp, progress))
        event = ThreeEventDirectSession._fresh_pre_action_event(session)
        self.assertEqual(event["type"], grasp["type"])
        self.assertEqual(
            event["combined_trigger_reasons"], [grasp["type"], progress["type"]]
        )
        self.assertEqual(event["additional_events"], [progress])
        self.assertEqual((grasp, progress), originals)


if __name__ == "__main__":
    unittest.main()
