"""Bounded two-phase EEF execution; no object state or success inference."""

from copy import deepcopy
import unittest

import test_press_continuation as fixture
from support import mixed_response, composed_tools_double, composition
from event_trigger.engine.press_recovery import targets
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    validate_shape,
)


class PressRecoveryTests(unittest.TestCase):
    def setUp(self):
        fixture.PressContinuationTests.setUp(self)
        self.s.packet["task"] = "episode_alpha"

    def response(self):
        r = mixed_response(self.s, "eef", 5)
        r["press_actions"] = {"left": "load"}
        r["target"]["left"]["position"][2] -= 0.02
        r["press_retreat"] = dict(load_steps=3, distance_m=0.015)
        return r

    def execute(self, r):
        with self.s.bind_operation_review(r):
            return self.s.run_mixed_correction(r)

    def test_load_and_retreat_share_one_review_and_five_actual_acks(self):
        s = self.s
        before = s.task.take_action_cnt
        goal = deepcopy(s._condition_summary())
        reviews = len(s.reviews)
        r = self.response()
        out = self.execute(r)
        self.assertEqual(s.task.take_action_cnt - before, 5)
        self.assertEqual(len(s.reviews) - reviews, 1)
        actual = s._experience[-5:]
        self.assertEqual(
            [x["target"]["left"]["position"][2] for x in actual],
            [r["target"]["left"]["position"][2]] * 3
            + [r["target"]["left"]["position"][2] + 0.015] * 2,
        )
        self.assertTrue(
            all(x["target"]["right"] == r["target"]["right"] for x in actual)
        )
        self.assertIsNotNone(s._press_cycles()["left"]["end"])
        self.assertEqual(s._condition_summary(), goal)
        self.assertFalse(s._press_profile["outcome_verified"])
        self.assertTrue(s.segments[-1]["press_recovery"]["loading_target_reached"])
        self.assertIsNotNone(out["packet"])

    def test_unreached_loading_target_returns_without_unloading(self):
        s = self.s
        before = s.task.take_action_cnt
        execute = s.native.controller.execute

        def short(task, action):
            action = action.copy()
            action[2] += 0.006
            return execute(task, action)

        s.native.controller.execute = short
        r = self.response()
        self.execute(r)
        self.assertEqual(s.task.take_action_cnt - before, 3)
        self.assertIsNone(s._press_cycles()["left"]["end"])
        self.assertFalse(s.segments[-1]["press_recovery"]["retreat_authorized"])
        self.assertFalse(s._press_profile["outcome_verified"])

    def test_tracking_failure_prevents_preauthorized_retreat(self):
        s = self.s
        before = s.task.take_action_cnt
        execute = s.native.controller.execute

        def fail(task, action):
            status = execute(task, action)
            status["tracking_ok"] = False
            return status

        s.native.controller.execute = fail
        self.execute(self.response())
        self.assertEqual(s.task.take_action_cnt - before, 1)
        self.assertIsNone(s._press_cycles()["left"]["end"])

    def test_invalid_plan_is_rejected_before_any_motion(self):
        for update in [
            dict(load_steps=5, distance_m=0.01),
            dict(load_steps=True, distance_m=0.01),
            dict(load_steps=2, distance_m=0.05),
            dict(load_steps=2, distance_m=float("nan")),
        ]:
            r = self.response()
            r["press_retreat"] = update
            before = self.s.task.take_action_cnt
            with self.assertRaises(ValueError):
                self.execute(r)
            self.assertEqual(self.s.task.take_action_cnt, before)

    def test_task_name_does_not_change_declared_loading_but_nonloading_is_rejected(
        self,
    ):
        r = self.response()
        self.s.task_name = "generic_transfer"
        self.assertEqual(len(targets(self.s, r, [r["target"]] * 5)), 5)
        self.s.task_name = "episode_alpha"
        r["press_actions"]["left"] = "inspect"
        with self.assertRaises(ValueError):
            targets(self.s, r, [r["target"]] * 5)

    def test_schema_bind_supports_both_original_eef_and_combined_retreat(self):
        s = self.s
        del s.publish
        s._next_event = deepcopy(s.current_event)
        s.publish("Current press recovery boundary")
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        r = self.response()
        r["request_id"] = s.request_id
        decision = {
            k: v for k, v in r.items() if k in ticket.branches["eef"]["properties"]
        }
        validate_shape(dict(decision=decision), ticket.schema)
        bound = ticket.bind(decision, tools.request)
        self.assertEqual(bound["press_retreat"], r["press_retreat"])
        old = deepcopy(decision)
        old.pop("press_retreat")
        validate_shape(dict(decision=old), ticket.schema)
        ticket.bind(old, tools.request)
        before = s.task.take_action_cnt
        tools.act(str(tools.observation_path), bound)
        self.assertEqual(s.task.take_action_cnt - before, 5)
        self.assertIsNotNone(s._press_cycles()["left"]["end"])

    def test_retry_remains_one_current_occurrence(self):
        s = self.s
        r = self.response()
        self.execute(r)
        old = deepcopy(s._press_cycles()["left"])
        goal = s._operation_goal()
        r = self.response()
        r["press_actions"]["left"] = "retry_failed"
        r["assessment"]["execution_status"] = "failed"
        self.execute(r)
        self.assertEqual(s._operation_goal(), goal)
        self.assertGreater(s._press_cycles()["left"]["start"], old["start"])
        self.assertFalse(s._press_profile["outcome_verified"])


if __name__ == "__main__":
    unittest.main()
