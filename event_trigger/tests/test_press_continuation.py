"""Exercise sparse continuation through the real engine, ticket and tool chain."""

from copy import deepcopy
import unittest

import test_press_routine as fixtures
from support import mixed_response, composed_tools_double, composition
from event_trigger.engine import press_continuation as continuation
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.engine.episode_tools import tool_specs


class PressContinuationTests(unittest.TestCase):
    def setUp(self):
        fixtures.PressRoutineTests.setUp(self)
        s = self.s
        publish = s.publish

        def present(reason):
            # The shared fixture stubs image publication; apply the production
            # passive metadata hooks around that stub, leaving execution real.
            continuation.finish_review(s)
            packet = publish(reason)
            from event_trigger.engine.press_routine import attach
            from event_trigger.engine.press_cycles import review

            attach(s, packet)
            packet["press_review"] = review(s._press_cycles())
            continuation.attach(s, packet)
            return packet

        s.publish = present
        s._submission_event = lambda: (
            dict(
                type="SUBTASK_SUBMISSION_REVIEW",
                layer="SUBTASK",
                blocking=True,
                evidence={},
            )
            if s.task.take_action_cnt >= 1
            else None
        )
        s.run_mixed_keep(mixed_response(s, "keep_system0"))
        s._submission_event = lambda: None
        self.assertEqual(s.task.take_action_cnt, 1)
        self.assertTrue(continuation.offered(s.packet))

    def response(self):
        r = mixed_response(self.s, "keep_system0")
        r.pop("steps", None)
        return r

    def test_one_decision_reaches_loaded_low_before_ascent_without_chunk_reviews(self):
        s = self.s
        before = deepcopy(s._condition_summary())
        out = s.run_mixed_keep(self.response())
        self.assertEqual(
            out["packet"]["supervisor_event"]["type"], "PRESS_LOW_POINT_REVIEW"
        )
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(len(s.reviews), 2)
        self.assertEqual(len(s.action_reviews), 0)
        self.assertEqual([r["source"] for r in s._experience].count("RULE_EEF"), 0)
        self.assertEqual(
            s._operation_goal(), (before["committed_idx"], before["current_subtask"])
        )
        self.assertFalse(s._press_profile["outcome_verified"])
        self.assertIsNone(s._press_continuation)
        self.assertTrue(
            all(
                len(r["before_images"]) == len(r["after_images"]) == 3
                for r in s._experience
            )
        )

    def test_current_candidate_and_full_assessment_are_required_before_motion(self):
        for key, value in [("proposal_id", "stale"), ("request_id", "stale")]:
            with self.subTest(key=key):
                response = self.response()
                response[key] = value
                with self.assertRaises(ValueError):
                    self.s.run_mixed_keep(response)
                self.assertEqual(self.s.task.take_action_cnt, 1)
        for execution, intent in [
            ("failed", "misaligned"),
            ("progressing", "misaligned"),
            ("uncertain", "uncertain"),
            ("recovered", "aligned"),
        ]:
            response = self.response()
            response["assessment"].update(
                execution_status=execution, intent_status=intent
            )
            with self.assertRaises(ValueError):
                self.s.run_mixed_keep(response)
            self.assertEqual(self.s.task.take_action_cnt, 1)

    def test_real_progress_event_preempts_before_the_next_command(self):
        s = self.s
        s._progress_event = lambda: (
            dict(type="PROGRESS_DECLINE_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 3
            else None
        )
        out = s.run_mixed_keep(self.response())
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertIn(
            "PROGRESS_DECLINE_REVIEW",
            out["packet"]["supervisor_event"]["combined_trigger_reasons"],
        )
        self.assertIsNone(s._press_continuation)
        self.assertFalse(any(r["source"] == "RULE_EEF" for r in s._experience))

    def test_explicit_prefix_cannot_bypass_unreviewed_loaded_low(self):
        s = self.s
        response = mixed_response(s, "approve", 8)
        out = s.run_approved_policy(response)
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(s.action_reviews[-1]["executed_steps"], 2)
        self.assertFalse(any(r["source"] == "RULE_EEF" for r in s._experience))
        self.assertIsNone(s._press_continuation)

    def test_ordinary_policy_never_calls_the_eef_controller(self):
        s = self.s

        def unexpected(target):
            raise AssertionError("An automatic EEF request must not run")

        s.native.controller.propose = unexpected
        out = s.run_mixed_keep(self.response())
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(
            out["packet"]["supervisor_event"]["type"], "PRESS_LOW_POINT_REVIEW"
        )
        self.assertFalse(s._press_profile.get("routine_manual", False))

    def test_declared_press_is_task_independent_but_release_still_blocks(self):
        s = self.s
        s.task_name = "generic_transfer"
        self.assertTrue(continuation.eligible(s, s.packet))
        s.task_name = "episode_alpha"
        packet = deepcopy(s.packet)
        packet["supervisor_event"]["closure_evidence"] = dict(
            releases=[dict(arm="left")]
        )
        self.assertFalse(continuation.eligible(s, packet))
        s._mixed_grasp["goals"]["right"] = "release"
        self.assertFalse(continuation.eligible(s, s.packet))

    def test_binding_does_not_survive_an_uncommitted_goal_change(self):
        s = self.s
        original = s._before_system0_dispatch

        def mutate():
            s.semantic_version += 1
            return original()

        s._before_system0_dispatch = mutate
        from event_trigger.policy_agent.robodojo.io import ControllerContractError

        with self.assertRaises(ControllerContractError):
            s.run_mixed_keep(self.response())
        # No command may execute after the mutation.
        self.assertEqual(s.task.take_action_cnt, 1)

    def test_real_ticket_and_tool_route_accept_failed_attempt_with_aligned_recovery(
        self,
    ):
        s = self.s
        del s.publish
        s._next_event = deepcopy(s.current_event)
        s.publish("Real native publication for routine continuation")
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        branch = ticket.branches["keep_system0"]
        self.assertNotIn("steps", branch["properties"])
        self.assertNotIn("press_actuation_steps", branch["properties"])
        failed = self.response()
        failed["assessment"].update(
            execution_status="failed",
            execution_evidence="The target stayed unchanged through the visible completed attempt.",
            intent_evidence="The exact policy candidate continues loading toward the unresolved target.",
        )
        decision = {k: v for k, v in failed.items() if k in branch["properties"]}
        old_goal = s._operation_goal()
        response = ticket.bind(decision, tools.request)
        out = tools.act(str(tools.observation_path), response)
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertFalse(s._press_profile["outcome_verified"])
        self.assertEqual(s._operation_goal(), old_goal)
        self.assertEqual(response["assessment"]["execution_status"], "failed")
        self.assertEqual(
            s._policy_history[-1]["response"]["assessment"]["execution_status"],
            "failed",
        )
        self.assertEqual(s.packet["supervisor_event"]["type"], "PRESS_LOW_POINT_REVIEW")
        self.assertEqual([r["source"] for r in s._experience].count("RULE_EEF"), 0)

    def test_retreat_and_proposal_do_not_force_uncertain_occurrence_commit(self):
        s = self.s
        s.packet["press_review"]["states"] = dict(left="unloaded")
        s.packet["allowed_decisions"].append("accept_policy_transition")
        response = self.response()
        response["assessment"]["execution_status"] = "uncertain"
        before = s._operation_goal()
        s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(s._operation_goal(), before)
        self.assertFalse(s._press_profile["outcome_verified"])


if __name__ == "__main__":
    unittest.main()
