"""Ordinary approved execution preserves exact-prefix and event boundaries."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from support import composition, mixed_response, session_double, tools_double
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.io import InputError


class ApprovedPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = session_double(tmp.name)

    def prepare(self):
        s = self.s
        s._prepare_fresh_system0_proposal()
        s._next_event = s._operation_event()
        return s.publish("current interaction candidate")

    def ticket(self, packet):
        return DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))

    def test_schema_and_runtime_execute_all_32_exact_commands_then_review_new_plan(
        self,
    ):
        p = self.prepare()
        s = self.s
        ticket = self.ticket(p)
        self.assertEqual(
            ticket.branches["approve"]["properties"]["steps"]["maximum"], 32
        )
        self.assertNotIn("student", ticket.branches)
        self.assertNotIn("keep_system0", ticket.branches)
        decision = {
            k: v
            for k, v in mixed_response(s, "approve", 32).items()
            if k in ("mode", "reason", "steps", "assessment")
        }
        response = ticket.bind(decision, p)
        original = deepcopy(list(s.model.pending_actions))
        tools = tools_double(s)
        reply = tools.act(str(tools.observation_path), response)
        np.testing.assert_array_equal(s.task.actuator_calls, original)
        self.assertEqual((s.task.take_action_cnt, s.model.inference_count), (32, 2))
        self.assertNotEqual(
            reply["packet"]["system0_proposal"]["proposal_id"], response["proposal_id"]
        )
        self.assertIsNotNone(s._mixed_grasp_scope())
        self.assertEqual(s._policy_history[-1]["response"]["mode"], "approve")
        self.assertEqual(s.action_reviews[-1]["decision"], "approve")
        self.assertEqual({r["source"] for r in s._experience}, {"SYSTEM0_POLICY"})
        with self.assertRaises(ValueError):
            s.run_approved_policy(response)
        self.assertEqual(len(s.task.actuator_calls), 32)

    def test_short_approval_discards_suffix_without_skipping_the_next_review(self):
        self.prepare()
        s = self.s
        original = deepcopy(list(s.model.pending_actions))
        s.run_approved_policy(mixed_response(s, "approve", 20))
        np.testing.assert_array_equal(s.task.actuator_calls, original[:20])
        receipt = s.system0_prefix_replans[-1]
        self.assertEqual(
            (receipt["discarded_suffix"], receipt["native_actions_during_replan"]),
            (12, 0),
        )
        self.assertEqual(s.current_event["type"], "INTERACTION_MIX_REVIEW")

    def test_lift_and_transport_share_exact_prefix_without_claiming_capture(self):
        s = self.s
        s.model.fixed_openings = [1.0, 0.3]
        self.prepare()
        s.run_approved_policy(mixed_response(s, "approve", 1))
        before = s.task.take_action_cnt
        # RobotFK maps these synthetic joints to XYZ. The first half lifts;
        # the second translates at the same height, with no gripper change.
        for i, action in enumerate(s.model.pending_actions):
            action[7] = max(0, i - 15) * 0.001
            action[9] = min(i + 1, 16) * 0.001
        s.publish("one exact candidate spanning lift and transport")
        original = deepcopy(list(s.model.pending_actions))
        scope = deepcopy(s._mixed_grasp_scope())
        response = mixed_response(s, "approve", 32)
        response["assessment"].update(
            execution_status="uncertain",
            execution_evidence="Synthetic capture has not been visually confirmed",
            expected_next_intent="Lift and start transport while holding the gripper closed",
            predicted_next_intent="The selected candidate lifts then translates with closed grip",
            intent_evidence="Synthetic robot geometry supports the full selected prefix",
        )
        ticket = self.ticket(s.packet)
        bound = ticket.bind(
            {k: response[k] for k in ("mode", "reason", "steps", "assessment")},
            s.packet,
        )
        before_reviews = len(s.reviews)
        s.run_approved_policy(bound)
        np.testing.assert_array_equal(s.task.actuator_calls[before:], original)
        self.assertEqual(s.task.take_action_cnt, before + 32)
        self.assertEqual(len(s.reviews), before_reviews + 1)
        self.assertEqual(s.action_reviews[-1]["executed_steps"], 32)
        self.assertEqual(s.system0_prefix_replans[-1]["discarded_suffix"], 0)
        self.assertEqual(
            s._mixed_grasp_scope()["entry_step_id"], scope["entry_step_id"]
        )
        self.assertEqual(s._mixed_grasp_scope()["goals"], {"right": "acquire"})
        self.assertNotIn("right", s._acquired_grasp_arms)
        self.assertFalse(
            any(row["event"] == "interaction_handback" for row in s.mixed_grasp_events)
        )
        self.assertEqual(s.current_event["type"], "INTERACTION_MIX_REVIEW")

    def test_one_step_observation_and_longer_approval_share_one_execution_path(self):
        self.s.task.step_lim = 128
        self.prepare()
        s = self.s
        for steps in (1, 15, 16, 32):
            with self.subTest(steps=steps):
                p = s.packet
                ticket = self.ticket(p)
                decision = {
                    k: v
                    for k, v in mixed_response(s, "approve", steps).items()
                    if k in ("mode", "reason", "steps", "assessment")
                }
                response = ticket.bind(decision, p)
                original = deepcopy(list(s.model.pending_actions))
                before = s.task.take_action_cnt
                inferences = s.model.inference_count
                s.run_approved_policy(response)
                np.testing.assert_array_equal(
                    s.task.actuator_calls[before:], original[:steps]
                )
                self.assertEqual(s.task.take_action_cnt - before, steps)
                self.assertEqual(s.model.inference_count, inferences + 1)
                self.assertNotEqual(
                    s.packet["system0_proposal"]["proposal_id"], response["proposal_id"]
                )
                self.assertIsNotNone(s._mixed_grasp_scope())

    def test_removed_mode_is_rejected_before_any_execution(self):
        p = self.prepare()
        s = self.s
        ticket = self.ticket(p)
        decision = {
            k: v
            for k, v in mixed_response(s, "approve", 1).items()
            if k in ("mode", "reason", "steps", "assessment")
        }
        decision["mode"] = "student"
        with self.assertRaises(InputError):
            ticket.bind(decision, p)
        tools = tools_double(s)
        response = mixed_response(s, "approve", 1)
        response["mode"] = "student"
        with self.assertRaises(InputError):
            tools.act(str(tools.observation_path), response)
        self.assertEqual(s.task.actuator_calls, [])

    def test_uncertain_or_misaligned_candidate_cannot_use_ordinary_approval(self):
        self.prepare()
        s = self.s
        for intent in ("uncertain", "misaligned"):
            response = mixed_response(s, "approve", 32)
            response["assessment"]["intent_status"] = intent
            with self.subTest(intent=intent), self.assertRaises(ValueError):
                s.run_approved_policy(response)
        self.assertEqual(s.task.actuator_calls, [])

    def test_native_horizon_limits_schema_and_runtime(self):
        self.s.task.step_lim = 19
        p = self.prepare()
        s = self.s
        self.assertEqual(
            self.ticket(p).branches["approve"]["properties"]["steps"]["maximum"], 19
        )
        for steps in (20, 33):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                s.run_approved_policy(mixed_response(s, "approve", steps))
        self.assertEqual(s.task.actuator_calls, [])

    def test_changed_suffix_invalidates_even_a_short_approval(self):
        self.prepare()
        s = self.s
        response = mixed_response(s, "approve", 3)
        s.model.pending_actions[-1][5] += 0.01
        with self.assertRaisesRegex(ValueError, "chunk changed"):
            s.run_approved_policy(response)
        self.assertEqual(s.task.actuator_calls, [])

    def test_semantic_event_interrupts_long_approval(self):
        self.prepare()
        s = self.s
        event = dict(
            type="SUBTASK_SUBMISSION_REVIEW",
            layer="SUBTASK",
            blocking=True,
            evidence={},
        )
        with patch.object(
            s,
            "_submission_event",
            side_effect=lambda: event if s.task.take_action_cnt >= 3 else None,
        ):
            s.run_approved_policy(mixed_response(s, "approve", 32))
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(s.current_event["type"], "SUBTASK_SUBMISSION_REVIEW")
        self.assertIsNone(s._active_action_review)

    def test_predicted_opening_preserves_observed_hold_until_execution(self):
        s = self.s
        s.task.ownrobot.state[[6, 13]] = [0.08, 1.0]
        s.native.last_obs = s.native.observation()
        s._acquired_grasp_arms.add("left")
        s._prepare_fresh_system0_proposal()
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = [0.08 if i < 8 else 0.8, 1.0]
        self.assertIsNone(s._operation_event())
        self.assertIsNone(s._mixed_grasp_scope())
        self.assertEqual(s._acquired_grasp_arms, {"left"})
        self.assertEqual(s.task.take_action_cnt, 0)
        self.assertEqual(s.mixed_grasp_events, [])


if __name__ == "__main__":
    unittest.main()
