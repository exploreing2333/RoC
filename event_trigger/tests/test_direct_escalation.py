"""Escalation prerequisites use actual local execution, not extra model turns."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest

from support import (
    session_double,
    mixed_response,
    evidence as observation_evidence,
    composition,
)
from event_trigger.engine.direct_escalation import evidence, validate, REPEATED, LIMIT, SUSTAINED
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class DirectEscalationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = session_double(self.tmp.name)
        self.s._prepare_fresh_system0_proposal()
        self.s._next_event = self.s._operation_event()
        self.s.publish("initial candidate")
        self.s.run_approved_policy(mixed_response(self.s, "approve", 1))

    def correct(self, subgoal=None, target=None, status="failed"):
        response = mixed_response(self.s, "eef", 2)
        response["assessment"].update(
            intent_status="misaligned", execution_status=status
        )
        response["target"]["left"]["position"][0] += 0.01
        if target is not None:
            response["target"] = deepcopy(target)
        if subgoal:
            response["assessment"]["current_subgoal"] = subgoal
        self.s.run_mixed_correction(response)
        return response["target"]

    def takeover(self, reason=REPEATED):
        response = mixed_response(self.s, "takeover")
        response.update(reason=reason, evidence=observation_evidence(self.s))
        response["assessment"].update(
            execution_status="failed", intent_status="misaligned"
        )
        return response

    def test_first_mismatch_has_no_direct_branch_or_ownership_change(self):
        s = self.s
        ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
        self.assertNotIn("takeover", ticket.branches)
        before = (s.task.take_action_cnt, s.model.inference_count, s.owner_epoch)
        with self.assertRaisesRegex(ValueError, "Direct recovery requires"):
            s.start_mixed_takeover(self.takeover())
        self.assertEqual(
            before, (s.task.take_action_cnt, s.model.inference_count, s.owner_epoch)
        )
        self.assertEqual(s.owner, "system0")

    def test_two_distinct_executed_corrections_enable_existing_review(self):
        s = self.s
        initial = s.model.inference_count
        self.correct()
        self.assertNotIn("takeover", s.packet["allowed_decisions"])
        self.correct()
        self.assertIn("takeover", s.packet["allowed_decisions"])
        self.assertEqual(s.model.inference_count, initial + 2)
        self.assertEqual(
            [a["end"] - a["start"] for a in evidence(s)[REPEATED]["attempts"]], [2, 2]
        )
        ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
        self.assertEqual(
            ticket.branches["takeover"]["properties"]["reason"]["enum"],
            [REPEATED, LIMIT, SUSTAINED],
        )
        # No added response/evidence fields or eight-field assessment changes.
        self.assertEqual(
            set(ticket.branches["takeover"]["properties"]),
            {"mode", "reason", "assessment"},
        )
        self.assertEqual(
            len(ticket.branches["takeover"]["properties"]["assessment"]["properties"]),
            8,
        )

    def test_repeat_still_requires_current_misalignment_and_assessment(self):
        self.correct()
        self.correct()
        for field, value in [
            ("intent_status", "aligned"),
            ("intent_status", "uncertain"),
            ("execution_status", "uncertain"),
            ("current_subgoal", "   "),
        ]:
            with self.subTest(field=field, value=value):
                r = self.takeover()
                r["assessment"][field] = value
                with self.assertRaises(ValueError):
                    validate(self.s, r)

    def test_same_target_continuations_are_one_attempt(self):
        target = self.correct()
        # A held arm's tiny observed drift and quaternion sign are not a new goal.
        target["right"]["position"][2] += 0.00001
        target["right"]["quaternion_wxyz"] = [
            -v for v in target["right"]["quaternion_wxyz"]
        ]
        self.correct(
            target=target,
            status="progressing",
            subgoal="Finish reaching the same target.",
        )
        self.assertNotIn(REPEATED, evidence(self.s))
        self.assertNotIn("takeover", self.s.packet["allowed_decisions"])
        self.correct(target=target)
        self.assertNotIn(REPEATED, evidence(self.s))

    def test_new_attempt_requires_observed_failure_of_previous_attempt(self):
        self.correct()
        self.correct(status="progressing")
        self.assertNotIn(REPEATED, evidence(self.s))
        self.correct(status="uncertain")
        self.assertNotIn(REPEATED, evidence(self.s))

    def test_continuations_merge_before_a_distinct_failed_attempt(self):
        target = self.correct()
        start = self.s.segments[-1]["start_step"]
        self.correct(target=target, status="progressing")
        self.correct()
        attempts = evidence(self.s)[REPEATED]["attempts"]
        self.assertEqual(
            [(a["start"], a["end"]) for a in attempts],
            [(start, start + 4), (start + 4, start + 6)],
        )
        validate(self.s, self.takeover())

    def test_new_committed_goal_or_occurrence_cannot_borrow_old_attempts(self):
        self.correct()
        self.correct()
        s = self.s
        saved = deepcopy(s.segments)
        for value in (
            {"instance_id": "new-occurrence"},
            {"committed_idx": 99},
            {"current_subtask": "A newly committed repair objective"},
        ):
            s.segments = deepcopy(saved)
            s.segments[-1]["subtask_after"].update(value)
            self.assertNotIn(REPEATED, evidence(s))

    def test_waypoint_prose_is_not_a_recovery_identity(self):
        self.correct(subgoal="Clear the empty right hand.", status="failed")
        failure = self.s.segments[-1]["start_step"]
        self.correct(
            subgoal="Reorient and open above the cluster.", status="progressing"
        )
        s = self.s
        proof = deepcopy(evidence(s)[SUSTAINED])
        self.assertEqual(proof["failure_reported_at"], failure)
        self.assertEqual(
            proof["goal"],
            {
                k: s._condition_summary()[k]
                for k in ("instance_id", "committed_idx", "current_subtask")
            },
        )
        for label in (
            "Finish alignment.",
            "Descend around the object.",
            "Close across its sides.",
            "Lift clear.",
            "Transport to support.",
        ):
            self.correct(subgoal=label, status="progressing")
            self.assertEqual(evidence(s)[SUSTAINED], proof)
            self.assertIn("takeover", s.packet["allowed_decisions"])
        r = self.takeover(SUSTAINED)
        r["assessment"].update(
            current_subgoal="Complete the remaining recovery.",
            execution_status="progressing",
        )
        validate(s, r)
        self.assertFalse(s.takeovers)
        self.assertEqual(s.owner, "system0")

    def test_different_failed_waypoint_descriptions_preserve_repeated_failure(self):
        self.correct(subgoal="Reacquire the slipped object.")
        self.correct(subgoal="Open and change insertion direction.")
        proof = evidence(self.s)[REPEATED]
        self.assertNotEqual(
            proof["attempts"][0]["subgoal"], proof["attempts"][1]["subgoal"]
        )
        validate(self.s, self.takeover())

    def test_new_recovery_after_verified_handback_needs_its_own_failure(self):
        self.correct(subgoal="Old failed capture.")
        self.correct(subgoal="Old retry.")
        s = self.s
        boundary = s.task.take_action_cnt
        s.mixed_grasp_events.append(
            dict(event="interaction_handback", step_id=boundary)
        )
        self.correct(subgoal="Start a later operation.", status="progressing")
        self.correct(subgoal="Continue the later operation.", status="progressing")
        self.assertEqual(evidence(s), {})
        self.correct(
            subgoal="Observed failure of the later operation.", status="failed"
        )
        proof = evidence(s)[REPEATED]
        self.assertGreaterEqual(proof["attempts"][0]["start"], boundary)

    def test_same_candidate_or_zero_ack_is_not_a_second_attempt(self):
        self.correct()
        self.correct()
        s = self.s
        saved = deepcopy(s.segments)
        for mutation in ("same_candidate", "zero_ack", "not_fresh"):
            with self.subTest(mutation=mutation):
                s.segments = deepcopy(saved)
                if mutation == "same_candidate":
                    s.segments[-1]["candidate_review"]["proposal_id"] = s.segments[-2][
                        "candidate_review"
                    ]["proposal_id"]
                elif mutation == "zero_ack":
                    s.segments[-1]["executed_steps"] = 0
                else:
                    s.segments[-1]["candidate_review"]["source_chunk_serial"] = (
                        s._chunk_serial
                    )
                self.assertNotIn(REPEATED, evidence(s))

    def test_verified_interaction_clears_escalation(self):
        self.correct()
        self.correct()
        s = self.s
        events = deepcopy(s.mixed_grasp_events)
        s.mixed_grasp_events.append(
            dict(event="interaction_handback", step_id=s.task.take_action_cnt)
        )
        self.assertNotIn(REPEATED, evidence(s))

    def test_observation_prefix_keeps_unresolved_goal_proof(self):
        self.correct()
        self.correct()
        s = self.s
        attempts = deepcopy(evidence(s)[REPEATED]["attempts"])
        before = s.model.inference_count
        s.run_approved_policy(mixed_response(s, "approve", 1))
        self.assertEqual(s.model.inference_count, before + 1)
        self.assertEqual(evidence(s)[REPEATED]["attempts"], attempts)
        self.assertIn("takeover", s.packet["allowed_decisions"])
        for key, value in [
            ("execution_status", "uncertain"),
            ("intent_status", "aligned"),
        ]:
            response = self.takeover()
            response["assessment"][key] = value
            with self.assertRaises(ValueError):
                validate(s, response)
        validate(s, self.takeover())
        self.assertEqual(s.owner, "system0")  # Availability never dispatches takeover.

    def test_waypoints_do_not_erase_same_goal_failure_or_force_a_mode(self):
        self.correct()
        self.correct()
        s = self.s
        failure = deepcopy(evidence(s)[REPEATED])
        for status in ("progressing", "recovered", "progressing"):
            self.correct(status=status)
            self.assertEqual(evidence(s)[REPEATED], failure)
            self.assertIn("takeover", s.packet["allowed_decisions"])
            self.assertEqual(
                s.packet["recovery_context"]["eligible"][REPEATED], failure
            )
            response = self.takeover()
            response["assessment"]["execution_status"] = status
            validate(s, response)
            self.assertEqual(s.owner, "system0")
            self.assertFalse(s.takeovers)

    def test_waypoints_without_observed_failure_do_not_enable_takeover(self):
        for _ in range(4):
            self.correct(status="progressing")
        self.assertNotIn(REPEATED, evidence(self.s))
        self.assertNotIn("takeover", self.s.packet["allowed_decisions"])
        self.assertNotIn("recovery_context", self.s.packet)

    def test_goal_failure_and_two_distinct_repairs_offer_optional_sustained_recovery(
        self,
    ):
        self.correct(status="failed")
        self.assertEqual(evidence(self.s), {})
        self.correct(status="progressing")
        self.assertIn(SUSTAINED, evidence(self.s))
        self.assertNotIn(REPEATED, evidence(self.s))
        response = self.takeover(SUSTAINED)
        response["assessment"]["execution_status"] = "progressing"
        validate(self.s, response)
        self.assertEqual(self.s.owner, "system0")
        self.assertFalse(self.s.takeovers)
        self.s.start_mixed_takeover(response)
        self.assertEqual(self.s.owner, "gpt")
        self.assertEqual(self.s.takeover["completion_scope"], "entire_approved_subtask")

    def test_local_outcome_with_corrective_continuation_does_not_clear_goal_failure(
        self,
    ):
        self.correct(status="failed")
        s = self.s
        assessed = deepcopy(s.segments[-1]["response"]["assessment"])
        assessed["execution_status"] = "progressing"
        s.mixed_grasp_events.append(
            dict(
                event="interaction_handback",
                step_id=s.task.take_action_cnt,
                assessment=assessed,
                continuation=dict(mode="eef"),
                release_outcomes={"right": "released"},
            )
        )
        self.correct(status="progressing")
        self.assertIn(SUSTAINED, evidence(s))
        # A genuinely aligned handback retires proof, even in the same occurrence.
        s.mixed_grasp_events.append(
            dict(
                event="interaction_handback",
                step_id=s.task.take_action_cnt,
                assessment=dict(assessed, intent_status="aligned"),
                continuation=dict(mode="approve"),
            )
        )
        self.assertEqual(evidence(s), {})

    def test_sustained_recovery_cannot_use_just_uncertain_motion_or_a_resolved_goal(
        self,
    ):
        self.correct(status="uncertain")
        self.correct(status="progressing")
        self.assertEqual(evidence(self.s), {})
        self.s.mixed_grasp_events.append(
            dict(event="interaction_handback", step_id=self.s.task.take_action_cnt)
        )
        self.correct(status="failed", subgoal="Different recovery objective")
        self.assertEqual(evidence(self.s), {})

    def test_sustained_recovery_keeps_current_intent_and_uncertainty_checks(self):
        self.correct(status="failed")
        self.correct(status="progressing")
        for field, value in [
            ("intent_status", "aligned"),
            ("intent_status", "uncertain"),
            ("execution_status", "uncertain"),
            ("current_subgoal", ""),
        ]:
            response = self.takeover(SUSTAINED)
            response["assessment"][field] = value
            with self.assertRaises(ValueError):
                validate(self.s, response)

    def test_retained_failure_still_cannot_override_aligned_policy_recovery(self):
        self.correct()
        self.correct()
        self.correct(status="recovered")
        response = self.takeover()
        response["assessment"].update(
            execution_status="recovered", intent_status="aligned"
        )
        with self.assertRaisesRegex(ValueError, "aligned fresh candidate"):
            validate(self.s, response)

    def test_explicit_direct_after_successful_waypoint_keeps_whole_goal_scope(self):
        from event_trigger.engine.direct_input import direct_packet

        self.correct()
        self.correct()
        self.correct(status="progressing")
        s = self.s
        response = self.takeover()
        response["assessment"]["execution_status"] = "progressing"
        before = (s.model.inference_count, s.task.take_action_cnt)
        s.start_mixed_takeover(response)
        self.assertEqual(before, (s.model.inference_count, s.task.take_action_cnt))
        self.assertEqual(s.owner, "gpt")
        self.assertEqual(s.takeover["completion_scope"], "entire_approved_subtask")
        packet = direct_packet(s.packet)
        for key in (
            "system0_proposal",
            "mixed_control",
            "operation_review",
            "recovery_context",
        ):
            self.assertNotIn(key, packet)

    def test_verified_handback_retires_retained_proof_and_public_context(self):
        self.correct()
        self.correct()
        self.correct(status="progressing")
        s = self.s
        s.mixed_grasp_events.append(
            dict(event="interaction_handback", step_id=s.task.take_action_cnt)
        )
        from event_trigger.engine.direct_escalation import filter_decisions

        filter_decisions(s, s.packet)
        self.assertEqual(evidence(s), {})
        self.assertNotIn("takeover", s.packet["allowed_decisions"])
        self.assertNotIn("recovery_context", s.packet)

    def test_prefix_between_two_corrections_is_not_itself_an_attempt(self):
        self.correct()
        s = self.s
        s.run_approved_policy(mixed_response(s, "approve", 1))
        self.assertNotIn(REPEATED, evidence(s))
        self.correct()
        attempts = evidence(s)[REPEATED]["attempts"]
        self.assertEqual([a["end"] - a["start"] for a in attempts], [2, 2])
        validate(s, self.takeover())

    def test_policy_prefix_cannot_turn_same_target_continuation_into_two_attempts(self):
        target = self.correct()
        s = self.s
        s.run_approved_policy(mixed_response(s, "approve", 1))
        self.correct(target=target)
        self.assertNotIn(REPEATED, evidence(s))

    def test_old_controller_failure_is_not_current_after_executed_policy_prefix(self):
        self.correct()
        s = self.s
        s.segments[-1]["controller_status"] = dict(
            status="tracking_failed", executed=True
        )
        self.assertIn(LIMIT, evidence(s))
        s.run_approved_policy(mixed_response(s, "approve", 1))
        self.assertNotIn(LIMIT, evidence(s))
        self.assertNotIn(REPEATED, evidence(s))

    def test_limit_exception_requires_actual_current_controller_feedback(self):
        self.correct()
        s = self.s
        r = self.takeover(LIMIT)
        with self.assertRaises(ValueError):
            validate(s, r)
        # Replay measured controller failure; no inference from object truth.
        s.segments[-1]["controller_status"] = dict(
            status="tracking_failed", executed=True, tracking_ok=False
        )
        validate(s, r)
        r["assessment"]["execution_status"] = "progressing"
        with self.assertRaises(ValueError):
            validate(s, r)
        s.segments[-1]["controller_status"] = dict(
            status="planning_failed", error="host exception"
        )
        self.assertNotIn(LIMIT, evidence(s))

    def test_zero_ack_guard_rejection_is_limit_evidence_not_repeated_execution(self):
        self.correct()
        s = self.s
        segment = s.segments[-1]
        segment.update(
            start_step=s.task.take_action_cnt,
            executed_steps=0,
            controller_status=dict(status="rejected_ik", executed=False),
        )
        self.assertIn(LIMIT, evidence(s))
        self.assertNotIn(REPEATED, evidence(s))
        validate(s, self.takeover(LIMIT))

    def test_no_unfulfillable_failed_execution_branch_before_first_ack(self):
        self.correct()
        s = self.s
        s.task.take_action_cnt = 0
        s.segments[-1].update(
            start_step=0,
            end_step=0,
            executed_steps=0,
            controller_status=dict(status="rejected_ik", executed=False),
        )
        self.assertEqual(evidence(s), {})

    def test_direct_cannot_escape_whole_stage_by_reusing_local_attempts(self):
        self.correct()
        self.correct()
        s = self.s
        before = (s.model.inference_count, s.task.take_action_cnt)
        s.start_mixed_takeover(self.takeover())
        self.assertEqual(before, (s.model.inference_count, s.task.take_action_cnt))
        self.assertEqual(s.takeover["completion_scope"], "entire_approved_subtask")
        self.assertEqual(evidence(s), {})


if __name__ == "__main__":
    unittest.main()
