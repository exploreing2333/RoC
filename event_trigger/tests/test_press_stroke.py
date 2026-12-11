"""Mechanical turn boundaries and original bounded execution, without models."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from support import session_double, mixed_response
from event_trigger.engine import press_stroke as depth


def records(heights, arm="left", start=0):
    def pose(z):
        return {
            a: dict(
                position=[0.0, 0.0, z if a == arm else 0.1],
                quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            )
            for a in ("left", "right")
        }

    return [
        dict(
            before_step_id=start + i,
            after_step_id=start + i + 1,
            before_eef=pose(a),
            after_eef=pose(b),
        )
        for i, (a, b) in enumerate(zip(heights, heights[1:]))
    ]


class StrokeRules(unittest.TestCase):
    def test_plateau_and_small_jitter_preserve_the_same_stroke(self):
        r = records([0.1, 0.09, 0.08, 0.08003, 0.07998])
        stroke = depth.active_stroke(r, 0, 4, "left")
        self.assertEqual((stroke["start_ack"], stroke["low_ack"]), (0, 4))

    def test_actual_retreat_then_new_descent_rearms_a_new_occurrence(self):
        r = records([0.1, 0.09, 0.08, 0.083, 0.087, 0.08])
        stroke = depth.active_stroke(r, 0, 5, "left")
        self.assertEqual((stroke["start_ack"], stroke["low_ack"]), (4, 5))
        self.assertIsNone(depth.active_stroke(r[:3], 0, 3, "left"))

    def test_small_resolved_rise_does_not_merge_the_next_large_descent(self):
        r = records([0.1, 0.09, 0.08, 0.0816, 0.081, 0.079, 0.07])
        stroke = depth.active_stroke(r, 0, 6, "left")
        self.assertEqual((stroke["start_ack"], stroke["low_ack"]), (3, 6))
        # Sub-millimetre oscillation cannot create another 2 mm descent run.
        r = records([0.1, 0.09, 0.08, 0.0802, 0.0799, 0.0801])
        self.assertIsNone(depth.active_stroke(r, 0, 5, "left"))

    def test_gaps_and_a_missing_current_ack_do_not_invent_continuity(self):
        r = records([0.1, 0.09, 0.08, 0.07])
        self.assertIsNone(depth.active_stroke([r[0], r[2]], 0, 3, "left"))
        self.assertIsNone(depth.active_stroke(r[:2], 0, 3, "left"))


class TurnInterception(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.s = s = session_double(t.name)
        s.task_name = "episode_alpha"
        s.press_routine_config = dict(enabled=True)
        s.task.ownrobot.state[[6, 13]] = 0.0
        s.task.ownrobot.state[[2, 9]] = 0.1
        s.model.fixed_openings = 0.0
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
            action[[2, 9]] = ([0.09, 0.08, 0.07, 0.075][min(i, 3)], 0.1)
        s.publish("exact candidate containing a downward-to-upward turn")

    def reach_turn(self, approved=False):
        s = self.s
        with patch("event_trigger.engine.press_intent.descent_cues", return_value=[]):
            if approved:
                reply = s.run_approved_policy(mixed_response(s, "approve", 8))
            else:
                reply = s.run_mixed_keep(mixed_response(s, "keep_system0"))
        return reply

    def test_turn_stops_before_the_first_ascent_with_zero_extra_model_calls(self):
        self.reach_turn()
        s = self.s
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertAlmostEqual(s._eef_summary()["left"]["position"][2], 0.07)
        self.assertEqual(
            s.current_event["evidence"]["trigger"],
            "localized_press_before_first_ascent",
        )
        self.assertNotIn("depth_extension", s.packet.get("press_review", {}))
        self.assertTrue(all("extra_down_m" not in row for row in depth.due(s)))
        self.assertFalse(s._press_profile["outcome_verified"])
        self.assertEqual(s.owner, "system0")

    def test_a_previously_approved_prefix_cannot_hide_the_turn(self):
        self.reach_turn(approved=True)
        s = self.s
        self.assertEqual(s.action_reviews[-1]["requested_steps"], 8)
        self.assertEqual(s.action_reviews[-1]["executed_steps"], 3)
        self.assertEqual(len(s.task.actuator_calls), 3)

    def test_undeclared_press_and_disabled_config_retain_original_motion(self):
        for name, enabled in [("generic_transfer", True), ("episode_alpha", False)]:
            with self.subTest(task=name, enabled=enabled):
                s = self.s
                s.task_name = name
                s.press_routine_config["enabled"] = enabled
                if name == "generic_transfer":
                    s._press_profile["arms"] = ()
                s._experience = records([0.1, 0.09, 0.08])
                s.task.take_action_cnt = 2
                s.task.ownrobot.state[2] = 0.08
                self.assertEqual(depth.due(s), [])

    def test_another_task_executes_its_exact_approved_prefix_across_the_turn(self):
        s = self.s
        s.task_name = "generic_transfer"
        s._press_profile["arms"] = ()
        original = deepcopy(list(s.model.pending_actions))
        s._submission_event = lambda: (
            dict(type="SUBTASK_TRANSITION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 5
            else None
        )
        with patch("event_trigger.engine.press_intent.descent_cues", return_value=[]):
            s.run_approved_policy(mixed_response(s, "approve", 8))
        self.assertEqual(s.task.take_action_cnt, 5)
        for actual, expected in zip(s.task.actuator_calls, original[:5]):
            self.assertEqual(actual.tolist(), expected.tolist())
        self.assertNotIn("depth_extension_receipts", s._press_profile)

    def test_tracking_residual_cannot_hide_commanded_down_to_up_turn(self):
        self.reach_turn()
        s = self.s
        # Last target was below the measured endpoint. The next target rises
        # relative to that command while still lying below the measured EEF.
        s._experience[-1]["executed_action"][2] = 0.0675
        first = s.model.pending_actions[0]
        first[2] = 0.0698
        self.assertLess(first[2], s._eef_summary()["left"]["position"][2])
        found = depth.due(s)
        self.assertEqual(len(found), 1)
        self.assertGreater(found[0]["next_command_delta_z_m"], 0.002)
        self.assertLess(found[0]["next_command_delta_from_measured_z_m"], 0)

    def test_first_further_descent_is_executed_before_a_later_turn(self):
        self.reach_turn()
        s = self.s
        s.model.pending_actions[0][2] = 0.069
        s.model.pending_actions[1][2] = 0.08
        self.assertEqual(depth.due(s), [])

    def test_small_first_rise_uses_nearby_command_trend_before_execution(self):
        self.reach_turn()
        s = self.s
        last_z = s._experience[-1]["executed_action"][2]
        for action, z in zip(
            s.model.pending_actions,
            [last_z + 0.00001, last_z + 0.0004, last_z + 0.0008],
        ):
            action[2] = z
        self.assertEqual(len(depth.due(s)), 1)

    def test_lookahead_never_uses_commands_outside_native_horizon(self):
        self.reach_turn()
        s = self.s
        s.task.step_lim = 4
        last = s._experience[-1]["executed_action"][2]
        for a, z in zip(
            s.model.pending_actions, [last + 0.00001, last + 0.0004, last + 0.0008]
        ):
            a[2] = z
        self.assertEqual(depth.due(s), [])

    def test_numerical_plateau_waits_for_the_real_first_ascent(self):
        self.reach_turn()
        s = self.s
        last = s._experience[-1]["executed_action"][2]
        for a, z in zip(
            s.model.pending_actions, [last + 4e-8, last + 0.0004, last + 0.0008]
        ):
            a[2] = z
        self.assertEqual(depth.due(s), [])
        s.model.pending_actions[0][2] = last + 0.00001
        self.assertEqual(len(depth.due(s)), 1)


if __name__ == "__main__":
    unittest.main()
