"""Unknown effect can permit suitable policy motion without fabricated success."""

from copy import deepcopy
import unittest

from test_press_lowpoint import PressLowPointTests
from support import composed_tools_double, composition
from event_trigger.engine import press_lowpoint as low
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    validate_shape,
)


class UnverifiedLowReviewTests(unittest.TestCase):
    def setUp(self):
        PressLowPointTests.setUp(self)

    def response(self):
        r = PressLowPointTests.response(self, "policy_continue", bundle=False)
        r["steps"] = 2
        r["assessment"]["execution_evidence"] = (
            "A loading stroke occurred; target displacement is not established."
        )
        return r

    def execute(self, response):
        return PressLowPointTests.execute(self, response)

    def test_ticket_and_real_execution_allow_uncertain_aligned_unload_without_confirmation(
        self,
    ):
        s = self.s
        before = deepcopy(s._condition_summary())
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        r = self.response()
        actor = {
            k: v for k, v in r.items() if k in ticket.branches["approve"]["properties"]
        }
        validate_shape({"decision": actor}, ticket.schema)
        bound = ticket.bind(actor, tools.request)
        tools.act(str(tools.observation_path), bound)
        self.assertEqual(s.task.take_action_cnt, 5)
        self.assertIsNone(low.confirmed(s))
        self.assertFalse(s._press_profile["outcome_verified"])
        self.assertEqual(s._condition_summary(), before)
        self.assertEqual(low.window(s)["decision"], "policy_continue")
        self.assertEqual(low.window(s)["assessment"]["execution_status"], "uncertain")
        self.assertIsNotNone(s._press_cycles()["left"]["end"])
        self.assertFalse(any(r["source"] == "GPT_ACTION" for r in s._experience))

    def test_uncertainty_cannot_authorize_correction_success_claim_or_misaligned_motion(
        self,
    ):
        for damage in ("misaligned", "eef", "successor", "outcome"):
            with self.subTest(damage=damage):
                r = self.response()
                before = self.s.task.take_action_cnt
                if damage in ("failed", "progressing"):
                    r["assessment"]["execution_status"] = damage
                elif damage == "misaligned":
                    r["assessment"]["intent_status"] = "misaligned"
                elif damage == "eef":
                    r["mode"] = "eef"
                elif damage == "successor":
                    r["after_press_successor"] = {}
                else:
                    r["interaction_outcome"] = {"press_actuation_steps": {"left": 3}}
                with self.assertRaises(ValueError):
                    self.execute(r)
                self.assertEqual(self.s.task.take_action_cnt, before)
                self.assertIsNone(low.confirmed(self.s))

    def test_aligned_policy_self_recovery_retains_observed_failure(self):
        r = self.response()
        r["assessment"].update(
            execution_status="failed",
            execution_evidence="The target did not move; the next same-stroke policy motion remains suitable.",
        )
        self.execute(r)
        self.assertEqual(self.s.task.take_action_cnt, 5)
        self.assertIsNone(low.confirmed(self.s))
        self.assertEqual(low.window(self.s)["assessment"]["execution_status"], "failed")

    def test_uncertain_retreat_can_use_existing_policy_trust_without_false_success(
        self,
    ):
        from test_press_policy_trust import pending, bind, submit

        s = self.s
        self.execute(self.response())
        # The public fixture removes its temporary publishing wrapper.
        s.publish = s.publish
        s._submission_event = lambda: dict(
            type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True
        )
        tools, decision = pending(s)
        before = (s.task.take_action_cnt, s.task.scene.physics_steps)
        index = s._condition_summary()["committed_idx"]
        response = bind(tools, decision)
        self.assertEqual(response["evidence"]["effect_status"], "unverified")
        self.assertEqual(response["evidence"]["completion_basis"], "policy_trusted")
        submit(s, tools, response)
        self.assertEqual((s.task.take_action_cnt, s.task.scene.physics_steps), before)
        self.assertEqual(s._condition_summary()["committed_idx"], index + 1)
        self.assertIsNone(low.confirmed(s))

    def test_retreat_cannot_bundle_a_new_loading_cycle(self):
        s = self.s
        # Existing exact phase guard must reject another descent after the rise.
        actions = list(s.model.pending_actions)
        for index, action in enumerate(actions):
            action[2] = 0.07 if index == 0 else 0.08 if index == 1 else 0.04
        s.publish("Same candidate with retreat then renewed descent")
        r = self.response()
        r["steps"] = 3
        before = s.task.take_action_cnt
        with self.assertRaises(ValueError):
            self.execute(r)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertIsNone(low.confirmed(s))
