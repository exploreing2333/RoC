"""Semantic/progress review remains an independent press-outcome backstop."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from support import session_double, mixed_response
from event_trigger.engine.press_intent import outcome_review_due


class PressReviewTimingTests(unittest.TestCase):
    def setUp(self):
        # Isolate the stage-event backstop from early button-descent routing,
        # which is covered with real candidate FK in test_declared_button_review.
        cue = patch("event_trigger.engine.press_intent.descent_cues", return_value=[])
        cue.start()
        self.addCleanup(cue.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = session_double(tmp.name)
        s = self.s
        s.task.ownrobot.state[[6, 13]] = 0.0
        s.task.ownrobot.state[[2, 9]] = 0.1
        s.native.last_obs = s.native.observation()
        s._press_profile = dict(
            goal=s._operation_goal(),
            arms=("left",),
            entry_step_id=0,
            outcome_verified=False,
        )
        s._prepare_fresh_system0_proposal()
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = 0.0
            action[[2, 9]] = [0.07 + abs(2 - i) * 0.01 if i < 6 else 0.1, 0.1]
        self.actions = [a.copy() for a in s.model.pending_actions]
        s.publish("ordinary current candidate")

    def event_at(self, step, kind="SUBTASK_TRANSITION_REVIEW"):
        self.s._submission_event = lambda: (
            dict(type=kind, layer="SUBTASK", blocking=True, evidence={})
            if self.s.task.take_action_cnt >= step
            else None
        )

    def test_descending_contact_and_retreat_reach_semantic_event_without_local_review(
        self,
    ):
        s = self.s
        self.event_at(6)
        before = deepcopy(s._condition_summary())
        reply = s.run_mixed_keep(mixed_response(s, "keep_system0"))
        self.assertEqual(s.task.take_action_cnt, 6)
        self.assertEqual(len(s.task.actuator_calls), 6)
        for actual, expected in zip(s.task.actuator_calls, self.actions):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(s.model.inference_count, 1)
        self.assertEqual(s._condition_summary(), before)
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "SUBTASK_TRANSITION_REVIEW"
        )
        self.assertEqual(s._mixed_grasp["goals"], {"left": "press"})
        self.assertTrue(s._mixed_grasp["press_motion"]["left"]["descended"])
        self.assertTrue(s._mixed_grasp["press_motion"]["left"]["retreated"])
        self.assertEqual(
            [e["event"] for e in s.mixed_grasp_events], ["stage_outcome_review"]
        )
        self.assertEqual(len(s._experience), 6)
        self.assertFalse(s._press_profile["outcome_verified"])

    def test_independent_progress_anomaly_can_review_when_semantics_never_advances(
        self,
    ):
        s = self.s
        s._submission_event = lambda: None
        s._progress_event = lambda: (
            dict(type="PROGRESS_STAGNATION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 6
            else None
        )
        reply = s.run_mixed_keep(mixed_response(s, "keep_system0"))
        self.assertEqual(s.task.take_action_cnt, 6)
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "PROGRESS_STAGNATION_REVIEW"
        )
        self.assertEqual(s._mixed_grasp["goals"], {"left": "press"})

    def test_no_stage_event_means_no_press_effect_review_or_extra_policy_replan(self):
        s = self.s
        s.task.step_lim = 8
        s._finish = lambda *a, **k: {"reason": "synthetic native horizon"}
        s._submission_event = s._progress_event = lambda: None
        s.run_mixed_keep(mixed_response(s, "keep_system0"))
        self.assertEqual(s.task.take_action_cnt, 8)
        self.assertEqual(s.model.inference_count, 1)
        self.assertIsNone(s._mixed_grasp)
        self.assertEqual(s.mixed_grasp_events, [])

    def test_early_transition_is_reviewed_without_inventing_retreat_or_actuation(self):
        s = self.s
        self.event_at(2)
        reply = s.run_mixed_keep(mixed_response(s, "keep_system0"))
        self.assertTrue(s._mixed_grasp["press_motion"]["left"]["descended"])
        self.assertFalse(s._mixed_grasp["press_motion"]["left"]["retreated"])
        self.assertNotIn("keep_system0", reply["packet"]["allowed_decisions"])
        self.assertNotIn("press_actuation_steps", reply["packet"])
        self.assertFalse(s._press_profile["outcome_verified"])

    def test_open_then_reclose_other_arm_reviews_its_new_acquisition(self):
        s = self.s
        s._acquired_grasp_arms.add("right")
        s.model.pending_actions[0][13] = 1.0
        event = s._operation_event()
        self.assertEqual(event["type"], "INTERACTION_MIX_REVIEW")
        self.assertEqual(event["evidence"]["releases"], [])
        self.assertEqual(s._mixed_grasp_scope()["goals"], {"right": "acquire"})
        self.assertEqual(s.task.actuator_calls, [])

    def test_only_fresh_stage_occurrence_can_supply_press_history(self):
        s = self.s
        old = deepcopy(s._press_profile)
        s.model._latest_progress_condition.planner_committed_idx += 1
        s._next_event = dict(
            type="PROGRESS_STAGNATION_REVIEW", layer="SUBTASK", blocking=True
        )
        s.publish("different occurrence")
        self.assertIsNone(s._mixed_grasp)
        self.assertEqual(s._press_profile, old)
        self.assertEqual(s.task.actuator_calls, [])

    def test_initial_and_local_feedback_do_not_become_stage_completion_events(self):
        for kind, layer in [
            ("INITIAL_REVIEW", "SUBTASK"),
            ("SYSTEM0_EDIT_RESULT_REVIEW", "ACTION"),
            ("INTERACTION_MIX_REVIEW", "ACTION"),
        ]:
            with self.subTest(kind=kind):
                packet = dict(
                    supervisor_event=dict(type=kind, layer=layer, blocking=True)
                )
                self.assertFalse(outcome_review_due(packet))
        self.assertTrue(
            outcome_review_due(dict(pending_transition={"proposal_id": "real"}))
        )
        self.assertTrue(
            outcome_review_due(
                dict(
                    supervisor_event=dict(
                        type="INTERACTION_MIX_REVIEW",
                        layer="ACTION",
                        additional_events=[
                            dict(
                                type="PROGRESS_DECLINE_REVIEW",
                                layer="SUBTASK",
                                blocking=True,
                            )
                        ],
                    )
                )
            )
        )

    def test_republishing_same_event_reuses_scope_and_never_resends_motion_history(
        self,
    ):
        s = self.s
        self.event_at(6)
        s.run_mixed_keep(mixed_response(s, "keep_system0"))
        scope = deepcopy(s._mixed_grasp)
        event_count = len(s.mixed_grasp_events)
        with patch.object(s, "_record_mixed_grasp") as record:
            s._open_stage_press_review(s.packet)
        record.assert_not_called()
        self.assertEqual(s._mixed_grasp, scope)
        self.assertEqual(len(s.mixed_grasp_events), event_count)
