"""Real engine routing: policy-only sparse press execution, no automatic EEF."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from support import session_double, mixed_response
from event_trigger.engine import press_routine as routine
from event_trigger.engine.press_cycles import review, stroke
from event_trigger.engine.press_evidence import compact_stroke
from event_trigger.engine.press_policy_trust import eligible


class PressRoutineTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.s = s = session_double(t.name)
        s.task_name = "episode_alpha"
        s.press_routine_config = dict(enabled=True)
        s.task.ownrobot.state[[2, 9]] = 0.1
        s.task.ownrobot.state[[6, 13]] = 0.82
        s.model.fixed_openings = 0.82
        s.model.fixed_heights = lambda i, ack, q: (
            (
                [0.09, 0.08, 0.07, 0.075][min(i, 3)]
                if ack == 0
                else float(q[2]) + 0.004 * (i + 1)
            ),
            0.1,
        )
        s.native.last_obs = s.native.observation()
        s._press_profile = dict(
            goal=s._operation_goal(),
            arms=("left",),
            preparation_arms=("left", "right"),
            entry_step_id=0,
            outcome_verified=False,
        )
        s._prepare_fresh_system0_proposal()
        s.publish("operator routine start")
        s._submission_event = lambda: (
            dict(
                type="SUBTASK_SUBMISSION_REVIEW",
                layer="SUBTASK",
                blocking=True,
                evidence={},
            )
            if s.task.take_action_cnt >= 8
            else None
        )
        s._progress_event = lambda: None

    def run_policy(self):
        return self.s.run_mixed_keep(mixed_response(self.s, "keep_system0"))

    def test_legacy_rule_config_executes_exact_candidate_without_any_eef(self):
        s = self.s
        original = deepcopy(list(s.model.pending_actions))
        with patch.object(
            s.native.controller,
            "propose",
            side_effect=AssertionError("Unrequested EEF"),
        ):
            out = self.run_policy()
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(s.model.step_count, 3)
        self.assertEqual(len(s.reviews), 1)
        self.assertEqual(
            out["packet"]["supervisor_event"]["type"], "PRESS_LOW_POINT_REVIEW"
        )
        self.assertEqual([r["source"] for r in s._experience], ["SYSTEM0_POLICY"] * 3)
        for actual, expected in zip(s.task.actuator_calls, original[:3]):
            self.assertEqual(actual.tolist(), expected.tolist())
        self.assertEqual(len(s.model.pending_actions), 29)
        self.assertNotIn("depth_extension_receipts", s._press_profile)
        self.assertFalse(s._press_profile["outcome_verified"])
        self.assertEqual(s.owner, "system0")
        self.assertTrue(
            all(
                len(r["before_images"]) == len(r["after_images"]) == 3
                for r in s._experience
            )
        )

    def test_policy_interval_ends_before_unreviewed_ascent(self):
        self.run_policy()
        s = self.s
        self.assertEqual(
            [(r["source"], r["start_step"], r["end_step"]) for r in s.segments],
            [("SYSTEM0_POLICY", 0, 3)],
        )
        self.assertEqual(
            [(r["source"], r["start_tick"], r["end_tick"]) for r in s._policy_history],
            [("SYSTEM0_POLICY", 0, 3)],
        )
        self.assertEqual(sum(r["executed_steps"] for r in s._policy_history), 3)

    def test_semantic_event_still_blocks_before_the_next_action(self):
        s = self.s
        s._submission_event = lambda: (
            dict(type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 3
            else None
        )
        self.run_policy()
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(len(s.model.pending_actions), 29)
        self.assertEqual(len(s.native.controller.requests), 0)

    def test_real_progress_event_still_blocks(self):
        s = self.s
        s._submission_event = lambda: None
        s._progress_event = lambda: (
            dict(type="PROGRESS_DECLINE_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 3
            else None
        )
        out = self.run_policy()
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertIn(
            "PROGRESS_DECLINE_REVIEW",
            out["packet"]["supervisor_event"]["combined_trigger_reasons"],
        )

    def test_exact_approved_prefix_is_not_truncated_by_an_automatic_supplement(self):
        s = self.s
        s._next_event = dict(
            type="PROGRESS_STAGNATION_REVIEW", layer="SUBTASK", blocking=True
        )
        s.publish("real event requests a selected observation prefix")
        s.run_approved_policy(mixed_response(s, "approve", 8))
        self.assertEqual(s.task.take_action_cnt, 3)
        approval = s.action_reviews[-1]
        self.assertEqual(
            (approval["requested_steps"], approval["executed_steps"]), (8, 3)
        )
        self.assertNotEqual(approval.get("interrupted_by"), "operator_press_rule")
        self.assertEqual(len(s.native.controller.requests), 0)

    def test_actual_policy_load_and_retreat_remain_unverified_evidence(self):
        s = self.s
        # Isolate passive history bookkeeping; the separate low-point tests
        # exercise the new blocking pre-ascent review.
        with patch("event_trigger.engine.press_lowpoint.event", return_value=None):
            self.run_policy()
        cycle = s._press_cycles()["left"]
        self.assertIsNotNone(cycle["end"])
        self.assertEqual(cycle["provenance"], "operator_authorized_policy_load")
        packet = deepcopy(s.packet)
        packet["task"] = "episode_alpha"
        packet["press_review"] = review(s._press_cycles())
        packet["mixed_control"]["press_stroke"] = compact_stroke(
            stroke(s._experience, 8, s._press_cycles())
        )
        packet["allowed_decisions"].append("accept_transition")
        routine.attach(s, packet)
        self.assertTrue(eligible(packet))
        self.assertEqual(packet["press_execution_profile"]["source"], "SYSTEM0_POLICY")
        self.assertFalse(packet["press_execution_profile"]["automatic_depth_extension"])
        packet.pop("press_execution_profile")
        self.assertFalse(eligible(packet))
        self.assertFalse(s._press_profile["outcome_verified"])

    def test_other_task_keeps_original_motion(self):
        s = self.s
        s.task_name = "generic_transfer"
        original = deepcopy(list(s.model.pending_actions))
        s._press_profile["arms"] = ()
        with patch("event_trigger.engine.press_intent.descent_cues", return_value=[]):
            self.run_policy()
        self.assertEqual(s.task.take_action_cnt, 8)
        self.assertEqual(len(s.native.controller.requests), 0)
        for actual, expected in zip(s.task.actuator_calls, original[:3]):
            self.assertEqual(actual.tolist(), expected.tolist())

    def test_manual_correction_and_exclusive_owner_keep_their_original_routes(self):
        s = self.s
        s._press_profile["routine_manual"] = True
        self.assertFalse(routine.available(s))
        s._press_profile.pop("routine_manual")
        s.owner = "gpt"
        self.assertFalse(routine.available(s))

    def _assert_source_cadence(self, stride):
        s = self.s
        s.model.progress_stride = stride
        seen = [0]
        original = s.model._record_observation

        def record(observation):
            seen.append(s.task.take_action_cnt)
            original(observation)

        s.model._record_observation = record
        self.run_policy()
        self.assertEqual(seen, list(range(3)))
        self.assertEqual(s.model.inference_count, 1)
        self.assertEqual(s.task.scene.physics_steps, 9)

    def test_stride_one_retains_each_source_once(self):
        self._assert_source_cadence(1)

    def test_stride_two_retains_each_source_once(self):
        self._assert_source_cadence(2)

    def test_normal_chunk_replans_do_not_become_model_reviews(self):
        s = self.s
        s.task.step_lim = 100
        s.model.pending_actions.clear()
        s._system0_preview_prepared_for = None
        s._last_ingested_identity = None
        s.model.fixed_heights = lambda i, ack, q: (float(q[2]) - 0.0003 * (i + 1), 0.1)
        s._prepare_fresh_system0_proposal()
        s.publish("continuous ordinary descent")
        s._submission_event = lambda: (
            dict(type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 90
            else None
        )
        self.run_policy()
        self.assertEqual(s.task.take_action_cnt, 90)
        self.assertEqual(len(s.reviews), 1)
        self.assertGreaterEqual(s.model.inference_count, 3)
        self.assertTrue(all(e["source"] == "SYSTEM0_POLICY" for e in s._experience))

    def test_acquired_hand_opening_leaves_routine_policy_in_control(self):
        s = self.s
        s._acquired_grasp_arms = {"left"}
        s.task.ownrobot.state[6] = 0.1
        s.native.last_obs = s.native.observation()
        event = s._operation_event()
        self.assertIsNone(event)
        self.assertIsNone(s._mixed_grasp_scope())
        self.assertEqual(s.task.take_action_cnt, 0)

    def test_native_horizon_still_stops_exactly(self):
        s = self.s
        s.task.step_lim = 2
        s._finish = lambda reason, **kwargs: dict(
            reason=reason, native_actions=s.task.take_action_cnt
        )
        out = self.run_policy()
        self.assertEqual(out["result"]["native_actions"], 2)
        self.assertEqual(s.task.take_action_cnt, s.model.step_count)
        self.assertEqual(len(s.reviews), 1)
        self.assertEqual(s.model.inference_count, 1)


if __name__ == "__main__":
    unittest.main()
