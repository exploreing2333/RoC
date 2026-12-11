"""Exact continuation, combined outcome and recovery routing with synthetic ACKs."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from support import session_double, mixed_response, evidence, composition
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.engine.skill_routing import stage_for


class InteractionContinuityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.s = session_double(self.temp.name, legacy_release_review=True)
        self.s.task.step_lim = 180
        self.s._prepare_fresh_system0_proposal()
        for action in self.s.model.pending_actions:
            action[[6, 13]] = [1.0, 0.3]
        self.s._next_event = self.s._operation_event()
        self.s.publish("right acquisition")

    def capture(self, opening=True):
        s = self.s
        s.run_approved_policy(mixed_response(s, "approve", 1))
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = [1.0, 0.8 if opening and i >= 4 else 0.3]
        s.publish("measured capture with exact next candidate")

    def outcome(self, mode="approve", steps=6):
        s = self.s
        response = mixed_response(s, mode, steps)
        response["assessment"]["execution_status"] = "recovered"
        response["assessment"]["execution_evidence"] = (
            "Synthetic observed retained object moved with right fingers"
        )
        response["interaction_outcome"] = {"acquired_arms": ["right"]}
        response["evidence"] = evidence(s)
        return response

    def test_plain_prefix_and_correction_validate_the_mixed_decision_once(self):
        self.capture()
        s = self.s
        for mode in ("approve", "eef"):
            before = s.task.take_action_cnt
            response = mixed_response(s, mode, 1)
            method = (
                s.run_approved_policy if mode == "approve" else s.run_mixed_correction
            )
            with patch.object(
                s, "_validate_mixed", wraps=s._validate_mixed
            ) as validate:
                method(response)
                self.assertEqual(validate.call_count, 1)
            self.assertEqual(s.task.take_action_cnt, before + 1)

    def test_handback_executes_reviewed_prefix_before_any_replan(self):
        self.capture()
        s = self.s
        original = deepcopy(list(s.model.pending_actions))
        before = s.task.take_action_cnt
        inference = s.model.inference_count
        memory = deepcopy(s._condition_summary())
        response = mixed_response(s, "keep_system0", 6)
        response.update(evidence=evidence(s), acquired_arms=["right"])
        s.run_mixed_keep(response)
        np.testing.assert_array_equal(s.task.actuator_calls[before:], original[:6])
        self.assertEqual(s.model.inference_count, inference + 1)
        self.assertEqual(s._condition_summary(), memory)
        self.assertEqual(s._mixed_grasp_scope()["goals"]["right"], "release")
        self.assertTrue(s._mixed_grasp_scope()["release_opening_observed"]["right"])
        self.assertNotIn("right", s._acquired_grasp_arms)
        self.assertEqual(len(s.model.pending_actions), 32)

    def test_verified_handback_allows_three_neutral_transport_chunks_without_review(
        self,
    ):
        s = self.s
        s.model.fixed_openings = [1.0, 0.3]
        s.task.step_lim = 110
        self.capture(opening=False)
        before = s.task.take_action_cnt
        response = mixed_response(s, "keep_system0", 4)
        response.update(evidence=evidence(s), acquired_arms=["right"])
        reviews = len(s.reviews)
        reply = s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, 110)
        self.assertGreater(s.task.take_action_cnt - before, 3 * 32)
        self.assertGreaterEqual(s.model.inference_count, 4)
        self.assertEqual(len(s.reviews), reviews + 1)
        self.assertIsNone(s._mixed_grasp_scope())
        self.assertIsNotNone(reply["result"])
        self.assertEqual(s.action_reviews[-1]["requested_steps"], 4)
        self.assertEqual(s.action_reviews[-1]["executed_steps"], 4)
        self.assertIsNone(s._active_action_review)

    def test_transport_coalesces_expected_release_with_next_independent_event(self):
        s = self.s
        s.model.fixed_openings = lambda offset, start: [
            1.0,
            0.8 if start >= 37 and offset >= 12 else 0.3,
        ]
        self.capture(opening=False)
        s._progress_event = lambda: (
            dict(
                type="PROGRESS_DECLINE_REVIEW",
                layer="PROGRESS",
                blocking=True,
                evidence={},
            )
            if s.task.take_action_cnt >= 60
            else None
        )
        response = mixed_response(s, "keep_system0", 4)
        response.update(evidence=evidence(s), acquired_arms=["right"])
        before_reviews = len(s.reviews)
        reply = s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, 60)
        self.assertEqual(len(s.reviews), before_reviews + 1)
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "PROGRESS_DECLINE_REVIEW"
        )
        self.assertEqual(s._mixed_grasp_scope()["entry_step_id"], 37)
        self.assertEqual(s._mixed_grasp_scope()["goals"], {"right": "release"})
        self.assertGreaterEqual(s._grippers()[1], 0.5)
        self.assertFalse(any(e.get("release_outcomes") for e in s.mixed_grasp_events))
        self.assertEqual(
            reply["packet"]["supervisor_event"]["evidence"]["deferred_release"][
                "outcome"
            ],
            "unverified",
        )
        self.assertEqual(s.action_reviews[-1]["executed_steps"], 4)

    def test_combined_capture_and_release_prefix_needs_one_decision(self):
        self.capture()
        s = self.s
        original = deepcopy(list(s.model.pending_actions))
        before = s.task.take_action_cnt
        response = self.outcome()
        ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
        actor = {
            k: response[k]
            for k in ("mode", "reason", "steps", "assessment", "interaction_outcome")
        }
        bound = ticket.bind(actor, s.packet)
        before_reviews = len(s.reviews)
        s.run_approved_policy(bound)
        self.assertEqual(len(s.reviews), before_reviews + 1)
        np.testing.assert_array_equal(s.task.actuator_calls[before:], original[:6])
        self.assertEqual(s._mixed_grasp_scope()["goals"]["right"], "release")
        self.assertEqual(s.mixed_grasp_events[-1]["event"], "release_review_resumed")
        self.assertFalse(any(e.get("release_outcomes") for e in s.mixed_grasp_events))

    def test_confirmed_capture_can_combine_with_corrective_eef(self):
        self.capture()
        s = self.s
        response = self.outcome("eef", 2)
        response["target"]["right"]["gripper_closed"] = True
        response["target"]["right"]["position"][2] += 0.01
        response["assessment"]["intent_status"] = "misaligned"
        before = s.task.take_action_cnt
        reply = s.run_mixed_correction(response)
        self.assertEqual(s.task.take_action_cnt, before + 2)
        self.assertIn("right", s._acquired_grasp_arms)
        self.assertIsNotNone(reply["packet"]["mixed_control"])
        self.assertEqual(s.owner, "system0")

    def test_combined_outcome_schema_has_strict_complete_alternatives(self):
        self.capture()
        ticket = DecisionTicket(
            self.s.packet, composition().tool_specs(hybrid_direct=True)
        )

        def strict(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    self.assertEqual(set(node["required"]), set(node["properties"]))
                    self.assertIs(node["additionalProperties"], False)
                for child in node.values():
                    strict(child)
            elif isinstance(node, list):
                for child in node:
                    strict(child)

        strict(ticket.schema)
        response = self.outcome()
        actor = {
            k: response[k]
            for k in ("mode", "reason", "steps", "assessment", "interaction_outcome")
        }
        from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape

        validate_shape({"decision": actor}, ticket.schema)
        actor.pop("interaction_outcome")
        validate_shape({"decision": actor}, ticket.schema)

    def test_uncertain_handback_rejected_before_outcome_or_motion(self):
        self.capture()
        s = self.s
        response = mixed_response(s, "keep_system0", 5)
        response.update(evidence=evidence(s), acquired_arms=["right"])
        response["assessment"]["intent_status"] = "uncertain"
        before = s.task.take_action_cnt
        scope = deepcopy(s._mixed_grasp)
        with self.assertRaisesRegex(ValueError, "aligned"):
            s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertEqual(s._mixed_grasp, scope)
        self.assertNotIn("right", s._acquired_grasp_arms)

    def test_changed_candidate_cannot_commit_combined_capture(self):
        self.capture()
        s = self.s
        response = self.outcome()
        before = s.task.take_action_cnt
        s.model.pending_actions[0][7] += 0.01
        with self.assertRaisesRegex(ValueError, "chunk changed"):
            s.run_approved_policy(response)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertNotIn("right", s._acquired_grasp_arms)

    def test_pending_semantics_block_combined_next_action(self):
        self.capture()
        s = self.s
        goal = s._condition_summary()
        s.model.conditioner.pending_transition = dict(
            proposal_id="pending",
            from_committed_idx=goal["committed_idx"],
            to_committed_idx=goal["committed_idx"] + 1,
            from_subtask=goal["current_subtask"],
            candidate_subtask="Next real stage",
        )
        before = s.task.take_action_cnt
        inference = s.model.inference_count
        reply = s.run_approved_policy(self.outcome())
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertEqual(s.model.inference_count, inference)
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "SUBTASK_SUBMISSION_REVIEW"
        )
        self.assertEqual(s._condition_summary(), goal)

    def test_takeover_available_inside_failed_acquisition_and_locks_stage(self):
        self.capture(opening=False)
        s = self.s
        self.assertNotIn("takeover", s.packet["allowed_decisions"])
        for _ in range(2):
            correction = mixed_response(s, "eef", 1)
            correction["assessment"].update(
                intent_status="misaligned", execution_status="failed"
            )
            correction["target"]["left"]["position"][0] += 0.01
            s.run_mixed_correction(correction)
        self.assertIn("takeover", s.packet["allowed_decisions"])
        response = mixed_response(s, "takeover")
        response.update(evidence=evidence(s), reason="repeated_local_failure")
        response["assessment"].update(
            execution_status="failed", intent_status="misaligned"
        )
        before = s.task.take_action_cnt
        reply = s.start_mixed_takeover(response)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertEqual(s.owner, "gpt")
        self.assertEqual(stage_for(reply["packet"]), "direct")
        self.assertEqual(s.takeover["completion_scope"], "entire_approved_subtask")
        self.assertEqual(len(s.model.pending_actions), 0)
        self.assertIsNone(s._mixed_grasp_scope())
        with self.assertRaises(ValueError):
            s.run_until_event(
                request_id=s.request_id,
                reason="Cannot execute policy under direct ownership",
            )

    def test_one_correction_does_not_enable_takeover_on_repeated_publication(self):
        self.capture(opening=False)
        s = self.s
        response = mixed_response(s, "eef", 1)
        response["assessment"].update(
            execution_status="failed", intent_status="misaligned"
        )
        s.run_mixed_correction(response)
        for _ in range(3):
            s.publish("same physical correction, no new attempt")
            self.assertNotIn("takeover", s.packet["allowed_decisions"])


if __name__ == "__main__":
    unittest.main()
