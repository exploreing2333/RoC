"""Automatic grasp scope and exact execution; synthetic robot evidence only."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

if __package__:
    from .support import session_double, mixed_response, composition, evidence
else:
    from support import session_double, mixed_response, composition, evidence

from event_trigger.engine.grasp_mix import GraspMixSession
from event_trigger.engine.skill_routing import stage_for
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.robodojo_server.client import validate_dual_response


class GraspMixTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.session = session_double(self.temp.name, legacy_release_review=True)
        self.session._mixed_grasp = None
        self.session.mixed_grasp_events = []

    def prepare(self):
        s = self.session
        s._prepare_fresh_system0_proposal()
        s._next_event = s._operation_event()
        p = s.publish("synthetic mixed grasp")
        p["interaction_control_mode"] = "grasp_or_reviewed_press"
        p["mixed_control"] = dict(goals=deepcopy(s._mixed_grasp["goals"]))
        return p

    def test_closing_cue_enters_without_a_policy_judgment_or_any_ack(self):
        p = self.prepare()
        self.assertEqual(self.session._mixed_grasp["arms"], ["left", "right"])
        self.assertEqual(self.session.task.take_action_cnt, 0)
        self.assertEqual(self.session.reviews, [])
        self.assertEqual(stage_for(p), "grasp_mix")
        self.assertNotIn("grasp_support_review", p)

    def test_open_descent_does_not_enter_mix(self):
        s = self.session
        s._prepare_fresh_system0_proposal()
        for action in s.model.pending_actions:
            action[[6, 13]] = 1.0
            action[[2, 9]] = -0.01
        self.assertIsNone(s._operation_event())
        self.assertIsNone(s._mixed_grasp)
        self.assertEqual(s.task.take_action_cnt, 0)

    def test_prefix_executes_exact_commands_then_fresh_replan_and_mixed_review(self):
        self.prepare()
        s = self.session
        original = deepcopy(list(s.model.pending_actions))
        s.run_approved_policy(mixed_response(s, "approve", 3))
        np.testing.assert_array_equal(s.task.actuator_calls, original[:3])
        self.assertEqual(s.model.inference_count, 2)
        self.assertEqual(len(s.model.pending_actions), 32)
        self.assertEqual(s.current_event["type"], "INTERACTION_MIX_REVIEW")
        self.assertIsNotNone(s._mixed_grasp_scope())

    def test_maximum_approved_prefix_is_32_in_schema_and_runtime(self):
        p = self.prepare()
        s = self.session
        ticket = DecisionTicket(p, composition().tool_specs(hybrid_direct=True))
        self.assertEqual(
            ticket.branches["approve"]["properties"]["steps"]["maximum"], 32
        )
        with self.assertRaises(ValueError):
            s.run_approved_policy(mixed_response(s, "approve", 33))
        self.assertEqual(s.task.actuator_calls, [])

    def test_partial_capture_cannot_end_scope(self):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 1))
        response = mixed_response(s, "keep_system0")
        response["assessment"]["execution_status"] = "failed"
        response["assessment"]["execution_evidence"] = "Left retained; right hand empty"
        response["evidence"] = evidence(s)
        before = s.task.take_action_cnt
        with self.assertRaises(ValueError):
            s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertIsNotNone(s._mixed_grasp_scope())

    def test_acquisition_handback_binds_current_prefix_and_preserves_semantic_memory(
        self,
    ):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 24))
        for action in s.model.pending_actions:
            action[[6, 13]] = 0.4
        s.publish("holding continuation")
        response = mixed_response(s, "keep_system0")
        response["assessment"]["execution_status"] = "recovered"
        response["assessment"]["execution_evidence"] = (
            "Relevant targets actually retained after motion"
        )
        response["evidence"] = evidence(s)
        goal = deepcopy(s._condition_summary())
        count = s.model.inference_count
        # Observe the ordinary delegation boundary without consuming fake full task actions.
        with patch.object(
            s, "run_until_event", return_value={"delegated": True}
        ) as delegate:
            s.run_mixed_keep(response)
        self.assertIsNone(s._mixed_grasp_scope())
        self.assertEqual(s.model.inference_count, count)
        self.assertEqual(s._condition_summary(), goal)
        self.assertEqual(s.owner, "system0")
        self.assertEqual(s.native.controller.requests, [])
        self.assertEqual(s.mixed_grasp_events[-1]["event"], "interaction_handback")
        self.assertEqual(delegate.call_args.kwargs["steps"], response["steps"])
        self.assertEqual(
            delegate.call_args.kwargs["proposal_id"], response["proposal_id"]
        )

    def test_visible_grasp_verdict_binds_observed_arms_and_native_handback(self):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 24))
        for action in s.model.pending_actions:
            action[[6, 13]] = 0.4
        packet = s.publish("Observed holding continuation")
        ticket = DecisionTicket(packet, composition().tool_specs("gpt_only"))
        previous = mixed_response(s, "keep_system0")
        decision = dict(
            mode="keep_system0",
            steps=2,
            acquired_arms=previous["acquired_arms"],
            grasp_cue="The target is visibly retained in the closed gripper.",
        )
        for change in (
            dict(acquired_arms=[]),
            dict(grasp_cue=""),
            dict(steps=33),
            dict(mode="approve"),
            dict(interaction_outcome={}),
        ):
            with self.assertRaises(composition().InputError):
                ticket.bind(dict(decision, **change), packet)
        response = ticket.bind(decision, packet)
        self.assertEqual(
            response["assessment"]["execution_evidence"], decision["grasp_cue"]
        )
        self.assertEqual(response["proposal_id"], previous["proposal_id"])
        with patch.object(s, "run_until_event", return_value={}) as delegate:
            s.run_mixed_keep(response)
        self.assertIsNone(s._mixed_grasp_scope())
        self.assertEqual(delegate.call_args.kwargs["steps"], decision["steps"])
        self.assertEqual(
            s.mixed_grasp_events[-1]["acquired_arms"], decision["acquired_arms"]
        )

    def test_local_eef_correction_retains_mixed_scope_and_does_not_take_full_goal(self):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 1))
        response = mixed_response(s, "eef", 2)
        response["assessment"]["execution_status"] = "failed"
        response["target"] = {
            a: dict(s._eef_summary()[a], gripper_closed=False)
            for a in ("left", "right")
        }
        s.run_mixed_correction(response)
        self.assertEqual(s.owner, "system0")
        self.assertIsNone(s.takeover)
        self.assertIsNotNone(s._mixed_grasp_scope())
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(s._policy_history[-1]["source"], "GPT_ACTION")

    def test_interaction_handback_preserves_announced_semantic_submission_without_motion(
        self,
    ):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 1))
        goal = deepcopy(s._condition_summary())
        pending = dict(
            proposal_id="transition-during-release",
            from_committed_idx=goal["committed_idx"],
            to_committed_idx=goal["committed_idx"] + 1,
            from_subtask=goal["current_subtask"],
            candidate_subtask="Continue with the next item",
        )
        s.model.conditioner.pending_transition = pending
        s._next_event = s._submission_event()
        s.publish("simultaneous interaction and semantic review")
        self.assertIn(pending["proposal_id"], s._announced_transition_ids)
        response = mixed_response(s, "keep_system0")
        response["evidence"] = evidence(s)
        before = s.task.take_action_cnt
        result = s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertIsNone(s._mixed_grasp_scope())
        self.assertEqual(s._condition_summary(), goal)
        self.assertEqual(s._pending_transition(), pending)
        self.assertEqual(
            result["packet"]["supervisor_event"]["type"], "SUBTASK_SUBMISSION_REVIEW"
        )
        self.assertIn("complete_subtask", result["packet"]["allowed_decisions"])
        self.assertNotIn("mixed_control", result["packet"])

    def test_interaction_handback_preserves_independent_progress_event(self):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 1))
        s._next_event = dict(
            type="HIGH_NO_TRANSITION_REVIEW",
            layer="SUBTASK",
            blocking=True,
            evidence=dict(source_obs_id=1),
            closure_evidence=dict(closures=[{}]),
        )
        s.publish("progress review during interaction")
        response = mixed_response(s, "keep_system0")
        response["evidence"] = evidence(s)
        before = s.task.take_action_cnt
        result = s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertEqual(
            result["packet"]["supervisor_event"]["type"], "HIGH_NO_TRANSITION_REVIEW"
        )
        self.assertNotIn("closure_evidence", result["packet"]["supervisor_event"])
        self.assertIn("complete_subtask", result["packet"]["allowed_decisions"])

    def test_release_handback_stops_for_submission_after_exact_continuation_replan(
        self,
    ):
        s = self.session
        s.task.ownrobot.state[[6, 13]] = [0.08, 1.0]
        s.native.last_obs = s.native.observation()
        s._acquired_grasp_arms.add("left")
        s._prepare_fresh_system0_proposal()
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = [0.08 if i < 8 else 0.8, 1.0]
        s._next_event = s._operation_event()
        s.publish("release window")
        s.run_approved_policy(mixed_response(s, "approve", 32))
        goal = deepcopy(s._condition_summary())
        pending = dict(
            proposal_id="late-source-frame-reply",
            from_committed_idx=goal["committed_idx"],
            to_committed_idx=goal["committed_idx"] + 1,
            from_subtask=goal["current_subtask"],
            candidate_subtask="Operate the next item",
        )
        response = mixed_response(s, "keep_system0")
        response["evidence"] = evidence(s)
        response["release_outcomes"] = {"left": "released"}
        before = s.task.take_action_cnt
        prepare = s._prepare_fresh_system0_proposal

        def prepare_with_submission():
            prepare()
            s.model.conditioner.pending_transition = pending

        with patch.object(
            s, "_prepare_fresh_system0_proposal", side_effect=prepare_with_submission
        ):
            result = s.run_mixed_keep(response)
        self.assertEqual(s.task.take_action_cnt, before + response["steps"])
        self.assertEqual(s._pending_transition(), pending)
        self.assertEqual(s._condition_summary(), goal)
        # The next candidate has a new acquisition cue. It remains pending
        # alongside the independent semantic submission, with no extra ACKs.
        self.assertEqual(s._mixed_grasp_scope()["entry_step_id"], before)
        self.assertEqual(
            result["packet"]["supervisor_event"]["type"], "SUBTASK_SUBMISSION_REVIEW"
        )

    def test_owner_and_goal_changes_invalidate_scope(self):
        self.prepare()
        s = self.session
        s.owner_epoch += 1
        self.assertIsNone(s._mixed_grasp_scope())

    def test_complete_actor_assessment_is_preserved_without_host_subgoal_expansion(
        self,
    ):
        p = self.prepare()
        ticket = DecisionTicket(p, composition().tool_specs(hybrid_direct=True))
        response = mixed_response(self.session, "approve", 1)
        a = response["assessment"]
        decision = dict(
            mode="approve", steps=1, reason=response["reason"], assessment=deepcopy(a)
        )
        decision["assessment"]["task_progress"] = dict(
            verified_completed=["Actual left capture"],
            currently_attempting="Recover the unfinished right grasp",
            remaining=["Relocate the retained items"],
        )
        decision["assessment"]["current_subgoal"] = "Recover the unfinished right grasp"
        decision["assessment"]["expected_next_intent"] = "Reacquire the right target"
        bound = ticket.bind(decision, p)
        self.assertEqual(bound["assessment"], decision["assessment"])
        self.assertEqual(len(bound["assessment"]), 8)

    def test_gate_allows_aligned_self_recovery_and_limits_correction_to_failure_or_wrong_intent(
        self,
    ):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 1))
        request = s._mixed_request()
        self.assertEqual(request["gate_policy"], "failure-or-intent")
        for mode in ("approve", "edit", "eef"):
            for execution in ("progressing", "failed", "uncertain", "recovered"):
                for intent in ("aligned", "misaligned", "uncertain"):
                    response = mixed_response(s, mode, 1)
                    response["assessment"].update(
                        execution_status=execution, intent_status=intent
                    )
                    response["edit"] = {
                        a: dict(
                            delta_position=[0, 0, 0],
                            delta_rotation_vector=[0, 0, 0],
                            gripper="keep",
                        )
                        for a in ("left", "right")
                    }
                    response["target"] = {
                        a: dict(s._eef_summary()[a], gripper_closed=False)
                        for a in ("left", "right")
                    }
                    with self.subTest(mode=mode, execution=execution, intent=intent):
                        allowed = (
                            intent == "aligned"
                            if mode == "approve"
                            else execution == "failed" or intent == "misaligned"
                        )
                        if allowed:
                            validate_dual_response(response, request)
                        else:
                            with self.assertRaises(ValueError):
                                validate_dual_response(response, request)

    def test_edit_and_eef_lengths_are_1to5_without_a_one_step_override(self):
        self.prepare()
        s = self.session
        s.run_approved_policy(mixed_response(s, "approve", 1))
        request = s._mixed_request()
        for mode in ("edit", "eef"):
            for n in (0, 1, 5, 6):
                response = mixed_response(s, mode, n)
                response["assessment"]["execution_status"] = "failed"
                response["edit"] = {
                    a: dict(
                        delta_position=[0, 0, 0],
                        delta_rotation_vector=[0, 0, 0],
                        gripper="keep",
                    )
                    for a in ("left", "right")
                }
                response["target"] = {
                    a: dict(s._eef_summary()[a], gripper_closed=False)
                    for a in ("left", "right")
                }
                with self.subTest(mode=mode, steps=n):
                    if 1 <= n <= 5:
                        validate_dual_response(response, request)
                    else:
                        with self.assertRaises(ValueError):
                            validate_dual_response(response, request)


if __name__ == "__main__":
    unittest.main()
