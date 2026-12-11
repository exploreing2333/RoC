"""A provisional effector guess cannot force a fabricated actuation receipt."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from PIL import Image

from support import composition, evidence, mixed_response, session_double
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class PressReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = s = session_double(tmp.name)
        s.task.ownrobot.state[[6, 13]] = 0.0
        s.task.ownrobot.state[[2, 9]] = 0.1
        s.native.last_obs = s.native.observation()
        s._press_profile = dict(
            goal=s._operation_goal(),
            arms=("right",),
            entry_step_id=0,
            outcome_verified=False,
        )
        s._prepare_fresh_system0_proposal()
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = 0.0
            action[[2, 9]] = [0.06 if i == 0 else 0.1, 0.1]
        s._submission_event = lambda: (
            dict(type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 2
            else None
        )
        s.publish("synthetic current candidate")
        s.run_mixed_keep(mixed_response(s, "keep_system0"))

    def response(self, receipt):
        response = mixed_response(self.s, "keep_system0")
        response.update(press_actuation_steps=receipt, evidence=evidence(self.s))
        return response

    def test_actual_left_arm_closes_wrong_arm_intent_but_preserves_semantic_review(
        self,
    ):
        s = self.s
        self.assertEqual(s._mixed_grasp["goals"], {"right": "press"})
        self.assertFalse(s._mixed_grasp["press_motion"]["right"]["retreated"])
        self.assertIn("keep_system0", s.packet["allowed_decisions"])
        ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
        receipt_schema = ticket.branches["keep_system0"]["properties"][
            "press_actuation_steps"
        ]
        self.assertEqual(
            [set(b["properties"]) for b in receipt_schema["anyOf"]],
            [{"left"}, {"right"}, {"left", "right"}],
        )
        before = deepcopy(s._condition_summary())
        with patch.object(
            s, "run_until_event", return_value={"delegated": True}
        ) as execute:
            s.run_mixed_keep(self.response({"left": 1}))
        execute.assert_not_called()
        self.assertEqual(s.packet["supervisor_event"]["layer"], "SUBTASK")
        self.assertEqual(s._condition_summary(), before)
        self.assertIsNone(s._mixed_grasp)
        self.assertTrue(s._press_profile["outcome_verified"])
        self.assertEqual(s._acquired_grasp_arms, set())

    def test_stationary_declared_arm_does_not_gain_the_other_arms_motion(self):
        s = self.s
        before = (s.task.take_action_cnt, deepcopy(s._mixed_grasp))
        with self.assertRaisesRegex(ValueError, "cited acting arm"):
            s.run_mixed_keep(self.response({"right": 1}))
        self.assertEqual((s.task.take_action_cnt, s._mixed_grasp), before)

    def test_receipt_at_latest_ack_cannot_use_a_retreat_from_before_the_citation(self):
        s = self.s
        before = (s.task.take_action_cnt, deepcopy(s._mixed_grasp))
        with self.assertRaisesRegex(ValueError, "cited acting arm"):
            s.run_mixed_keep(self.response({"left": 2}))
        self.assertEqual((s.task.take_action_cnt, s._mixed_grasp), before)
