"""Operation review, acquisition lifecycle and host/actor error separation."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .support import composition, evidence, mixed_response, session_double
else:
    from support import composition, evidence, mixed_response, session_double
from event_trigger.engine.hybrid_session import HybridDirectSession, system0_decisions
from event_trigger.policy_agent.robodojo.io import ControllerContractError
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class ReviewBoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = session_double(tmp.name)

    def candidate(self, *, left=0.08, right=0.08, descend=False):
        s = self.s
        s.task.ownrobot.state[[6, 13]] = [left, right]
        s.task.take_action_cnt = s.model.step_count = 1
        s.native.last_obs = s.native.observation()
        s._prepare_fresh_system0_proposal()
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = [left, right]
            if descend:
                action[2] = -0.001 * (i + 1)

    def publish(self):
        self.s._next_event = self.s._operation_event()
        return self.s.publish("current action review")

    def test_stage_event_press_has_executable_approve_branch_not_unbounded_keep(self):
        self.candidate(descend=True)
        self.s._press_profile = dict(goal=self.s._operation_goal(), arms=("left",))
        self.s._next_event = dict(
            type="PROGRESS_STAGNATION_REVIEW", layer="SUBTASK", blocking=True
        )
        p = self.s.publish("stage outcome review")
        self.assertEqual(p["supervisor_event"]["type"], "PROGRESS_STAGNATION_REVIEW")
        self.assertEqual(self.s._mixed_grasp["goals"], {"left": "press"})
        ticket = DecisionTicket(p, composition().tool_specs(hybrid_direct=True))
        self.assertNotIn("keep_system0", ticket.branches)
        response = mixed_response(self.s, "approve", 2)
        decision = {k: response[k] for k in ("mode", "steps", "reason", "assessment")}
        decision["press_actions"] = None
        bound = ticket.bind(decision, p)
        expected = deepcopy(list(self.s.model.pending_actions)[:2])
        self.s.run_approved_policy(bound)
        np.testing.assert_array_equal(self.s.task.actuator_calls, expected)
        self.assertEqual(self.s.task.take_action_cnt, 3)
        self.assertEqual(self.s.model.inference_count, 2)

    def test_semantic_event_with_action_cue_also_requires_explicit_prefix(self):
        event = dict(
            type="SUBTASK_SUBMISSION_REVIEW",
            evidence={"proposed_stage": "next"},
            closure_evidence={"releases": [{"arm": "left"}]},
        )
        self.assertNotIn("keep_system0", system0_decisions(event))
        self.assertIn("complete_subtask", system0_decisions(event))
        self.assertIn("keep_system0", system0_decisions(dict(type="INITIAL_REVIEW")))

    def test_acquisition_cannot_be_declared_without_new_execution(self):
        modes = system0_decisions({}, grasp={"entry_step_id": 9}, step_id=9)
        self.assertNotIn("keep_system0", modes)
        self.assertIn(
            "keep_system0",
            system0_decisions({}, grasp={"entry_step_id": 9}, step_id=10),
        )

    def test_noninitial_schema_cannot_claim_execution_has_not_started(self):
        self.candidate(descend=True)
        self.s._press_profile = dict(goal=self.s._operation_goal(), arms=("left",))
        p = self.publish()
        ticket = DecisionTicket(p, composition().tool_specs(hybrid_direct=True))
        statuses = ticket.branches["approve"]["properties"]["assessment"]["properties"][
            "execution_status"
        ]["enum"]
        self.assertNotIn("not_started", statuses)

    def test_missing_host_prediction_is_not_an_actor_input_retry(self):
        self.candidate(descend=True)
        self.s._press_profile = dict(goal=self.s._operation_goal(), arms=("left",))
        self.publish()
        with self.assertRaises(ControllerContractError):
            self.s._validate_action_approval(
                steps=1,
                request_id=self.s.request_id,
                proposal_id=self.s.packet["system0_proposal"]["proposal_id"],
                prediction=None,
            )
        self.assertEqual(self.s.task.actuator_calls, [])

    def test_acquired_closed_jitter_does_not_reenter_but_unacquired_arm_does(self):
        self.candidate()
        self.s._acquired_grasp_arms.add("left")
        for action in self.s.model.pending_actions:
            action[6] = 0.05
        self.assertIsNone(self.s._operation_event())
        self.assertIsNone(self.s._mixed_grasp)
        for action in self.s.model.pending_actions:
            action[13] = 0.05
        event = self.s._operation_event()
        self.assertEqual(event["type"], "INTERACTION_MIX_REVIEW")
        self.assertEqual(self.s._mixed_grasp["arms"], ["right"])

    def test_acquired_hand_carry_or_place_descent_does_not_trigger(self):
        self.candidate(descend=True)
        self.s._acquired_grasp_arms.add("left")
        for action in self.s.model.pending_actions:
            action[6] = 0.05
        event = self.s._operation_event()
        self.assertIsNone(event)
        self.assertIsNone(self.s._mixed_grasp)

    def test_planned_reopen_close_is_reviewed_without_promoting_it_to_observed(self):
        self.candidate()
        self.s._acquired_grasp_arms.add("left")
        actions = self.s.model.pending_actions
        actions[0][6], actions[1][6] = 0.9, 0.7
        self.assertEqual(self.s._operation_event()["type"], "INTERACTION_MIX_REVIEW")
        self.assertIn("left", self.s._acquired_grasp_arms)
        self.assertEqual(self.s.task.actuator_calls, [])

    def test_actual_reopening_rearms_only_that_hand(self):
        self.candidate()
        self.s._acquired_grasp_arms.update(["left", "right"])
        action = self.s.task.ownrobot.get_qpos()
        action[6] = 0.7
        with patch.object(HybridDirectSession, "_append_native_row"):
            self.s._append_native_row(dict(action=action))
        self.assertEqual(self.s._acquired_grasp_arms, {"right"})

    def test_verified_handback_records_closed_arms(self):
        s = self.s
        s._prepare_fresh_system0_proposal()
        s._next_event = s._operation_event()
        s.publish("mixed acquisition")
        s.run_approved_policy(mixed_response(s, "approve", 1))
        response = mixed_response(s, "eef", 1)
        response["target"] = {
            a: dict(s._eef_summary()[a], gripper_closed=True) for a in ("left", "right")
        }
        s.run_mixed_correction(response)
        response = mixed_response(s, "keep_system0")
        response["evidence"] = evidence(s)
        with patch.object(s, "run_until_event", return_value={"delegated": True}):
            s.run_mixed_keep(response)
        self.assertEqual(s._acquired_grasp_arms, {"left", "right"})
