"""One actor decision closes an interaction and commits an observed successor."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.skill.instruction_delivery import InstructionDelivery
from event_trigger.engine.skill_routing import stage_for
from event_trigger.interaction_intent import requests_press_intent

from support import composition, assessment, mixed_response, evidence
from test_successor_recurrence import transaction, act, snapshot, PRESS


def decide(tools, **decision):
    ticket = DecisionTicket(tools.request, composition().tool_specs(hybrid_direct=True))
    return act(tools, ticket.bind(decision, tools.request))


def ready(session, tools, *, terminal=False):
    session.owner, session.takeover = "system0", None
    session.owner_epoch += 1
    session._next_event = session._operation_event()
    tools._packet(
        dict(result=None, packet=session.publish("Synthetic interaction entry"))
    )
    decide(
        tools,
        mode="approve",
        reason="Execute the measured candidate prefix",
        steps=1,
        assessment=assessment(),
        press_arms=[],
    )
    scope = session._mixed_grasp
    scope.update(
        arms=["left"],
        goals={"left": "release"},
        release_opening_observed={"left": True},
    )
    session._acquired_grasp_arms = {"left"}
    active = session._condition_summary()
    proposal = dict(
        schema="monitor.transition_candidate.v1",
        proposal_id="visible-stage-transition",
        from_committed_idx=active["committed_idx"],
        to_committed_idx=active["committed_idx"] + 1,
        from_subtask=active["current_subtask"],
        candidate_subtask="task_completed" if terminal else PRESS,
        memory_update=active["current_subtask"],
        memory_version=session.memory_version,
        completed_input=active["approved_completed_subtasks"]
        + [active["current_subtask"]],
    )
    session.model.conditioner.pending_transition = proposal
    session._next_event = session._submission_event()
    tools._packet(
        dict(
            result=None,
            packet=session.publish("Whole-stage completion is now reviewable"),
        )
    )
    decision = dict(
        mode="verify_completion" if terminal else "accept_transition",
        reason="The released object is stable and the complete approved goal is satisfied",
        entire_subtask_complete=True,
        requirements=[
            dict(
                description="All clauses of the approved stage are visually satisfied",
                satisfied=True,
            )
        ],
        completed=proposal["completed_input"],
        assessment=assessment(step=1),
        release_outcomes={"left": "released"},
    )
    if terminal:
        decision["entire_task_complete"] = True
    else:
        decision["press_arms"] = ["right"]
    return decision


class CombinedSemanticReviewTests(unittest.TestCase):
    def test_unfinished_stage_can_correct_while_successor_stays_pending_without_repair(
        self,
    ):
        with transaction() as (s, tools):
            ready(s, tools)
            pending = deepcopy(s._pending_transition())
            memory = deepcopy(s._condition_summary()["approved_completed_subtasks"])
            before = s.task.take_action_cnt
            response = mixed_response(s, "eef", 2)
            response["assessment"]["execution_status"] = "uncertain"
            decision = {
                key: response[key]
                for key in ("mode", "reason", "steps", "target", "assessment")
            }
            if requests_press_intent(tools.request, "eef"):
                decision["press_arms"] = []
            decide(tools, **decision)
            self.assertEqual(s.task.take_action_cnt, before + 2)
            self.assertEqual(s._pending_transition(), pending)
            self.assertEqual(
                s._condition_summary()["approved_completed_subtasks"], memory
            )
            self.assertEqual(s.model.conditioner.repair_calls, [])

    def test_direct_return_keeps_exact_pending_candidate_in_compact_input(self):
        with transaction() as (s, tools):
            current = s._condition_summary()
            memory = current["approved_completed_subtasks"] + [
                current["current_subtask"]
            ]
            proposal = dict(
                schema="monitor.transition_candidate.v1",
                proposal_id="direct-visible",
                from_committed_idx=current["committed_idx"],
                to_committed_idx=current["committed_idx"] + 1,
                from_subtask=current["current_subtask"],
                candidate_subtask=PRESS,
                memory_update=current["current_subtask"],
                completed_input=memory,
                memory_version=s.memory_version,
            )
            s.model.conditioner.pending_transition = proposal
            packet = tools._packet(
                dict(result=None, packet=s.publish("Returned direct completion"))
            )
            self.assertEqual(packet["pending_transition"], proposal)
            decide(
                tools,
                mode="accept_transition",
                reason="The recovered stage and next press are verified",
                entire_subtask_complete=True,
                completed=memory,
                press_arms=["left"],
                requirements=[
                    dict(description="Whole goal is complete", satisfied=True)
                ],
            )
            self.assertEqual(s.owner, "system0")
            self.assertEqual(s._press_arms(), {"left"})
            self.assertEqual(s.model.conditioner.successor_calls, [])

    def test_queried_terminal_is_verified_once_and_keeps_a_rejection_choice(self):
        with transaction(successor="task_completed") as (s, tools):
            current = s._condition_summary()
            facts = dict(
                entire_subtask_complete=True,
                completed=current["approved_completed_subtasks"]
                + [current["current_subtask"]],
                requirements=[
                    dict(description="Whole goal is complete", satisfied=True)
                ],
            )
            packet = decide(
                tools,
                mode="complete_subtask",
                reason="No pending proposal is available",
                **facts,
            )
            self.assertIn("verify_completion", packet["allowed_decisions"])
            self.assertIn("retry_successor", packet["allowed_decisions"])
            self.assertNotIn("handoff", packet["allowed_decisions"])
            decide(
                tools,
                mode="verify_completion",
                reason="The full instruction is visibly complete",
                entire_task_complete=True,
                **facts,
            )
            self.assertEqual(len(s.model.conditioner.successor_calls), 1)
            self.assertTrue(s.finished)
            self.assertEqual(tools.phase, "done")
            self.assertTrue(tools.result["agent_approved_task_complete"])

    def test_release_completion_and_successor_commit_need_one_decision_no_language_query(
        self,
    ):
        with transaction() as (s, tools):
            decision = ready(s, tools)
            before = s.task.take_action_cnt
            prior_inference = s.model.inference_count
            # An obsolete current-stage candidate may be wrong to continue;
            # semantic acceptance discards it rather than approving that motion.
            decision["assessment"]["intent_status"] = "misaligned"
            packet = decide(tools, **decision)
            self.assertEqual(s.task.take_action_cnt, before)
            self.assertEqual(s.model.conditioner.successor_calls, [])
            self.assertEqual(s.model.conditioner.memory_calls, [])
            self.assertEqual(s.model.inference_count, prior_inference + 1)
            self.assertEqual(s._condition_summary()["current_subtask"], PRESS)
            self.assertEqual(
                s._condition_summary()["approved_completed_subtasks"],
                decision["completed"],
            )
            self.assertEqual(s._press_arms(), {"right"})
            self.assertNotIn("left", s._acquired_grasp_arms)
            self.assertEqual(
                sum(e["event"] == "interaction_handback" for e in s.mixed_grasp_events),
                1,
            )
            self.assertEqual(s.transition_acceptances[-1]["status"], "committed")
            self.assertNotIn(
                "complete_stage_query_system05", [r["decision"] for r in s.reviews]
            )
            self.assertEqual(
                packet["system05"]["current_subtask_source"],
                "system05_pending_transition_acceptance",
            )

    def test_invalid_or_stale_completion_cannot_close_interaction_or_change_press_intent(
        self,
    ):
        for kind in ("partial", "stale", "release_unobserved"):
            with self.subTest(kind=kind), transaction() as (s, tools):
                decision = ready(s, tools)
                if kind == "partial":
                    decision["entire_subtask_complete"] = False
                elif kind == "stale":
                    s.model.conditioner.pending_transition["proposal_id"] = (
                        "unseen-replacement"
                    )
                else:
                    s._mixed_grasp["release_opening_observed"] = {}
                before = snapshot(s)
                scope = deepcopy(s._mixed_grasp)
                profile = deepcopy(s._press_profile)
                with self.assertRaises(composition().InputError):
                    decide(tools, **decision)
                self.assertEqual(snapshot(s), before)
                self.assertEqual(s._mixed_grasp, scope)
                self.assertEqual(s._press_profile, profile)
                self.assertFalse(
                    any(
                        e["event"] == "interaction_handback"
                        for e in s.mixed_grasp_events
                    )
                )

    def test_terminal_approval_finishes_without_committing_terminal_policy_text(self):
        with transaction() as (s, tools):
            decision = ready(s, tools, terminal=True)
            active = deepcopy(s._condition_summary())
            before = (s.task.take_action_cnt, s.model.inference_count)
            packet = decide(tools, **decision)
            self.assertTrue(packet["rollout_finished"])
            self.assertTrue(s.finished)
            self.assertEqual(tools.phase, "done")
            self.assertFalse(packet["result"]["native_success"])
            self.assertTrue(packet["result"]["agent_approved_task_complete"])
            self.assertEqual((s.task.take_action_cnt, s.model.inference_count), before)
            self.assertEqual(s._condition_summary(), active)
            self.assertEqual(s.model.conditioner.successor_calls, [])
            self.assertEqual(s.model.conditioner.repair_calls, [])
            self.assertIsNone(s._mixed_grasp_scope())

    def test_mixed_scope_cannot_complete_on_entry_without_physical_observation(self):
        with transaction() as (s, tools):
            ready(s, tools)
            s._mixed_grasp["entry_step_id"] = s.task.take_action_cnt
            packet = tools._packet(
                dict(
                    result=None,
                    packet=s.publish("No new observation since window entry"),
                )
            )
            self.assertNotIn("accept_transition", packet["allowed_decisions"])
            self.assertNotIn("verify_completion", packet["allowed_decisions"])

    def test_terminal_approval_has_no_next_policy_prefix_or_takeover(self):
        with transaction() as (s, tools):
            decision = ready(s, tools, terminal=True)
            stale = mixed_response(s, "eef", 2)
            before = s.task.take_action_cnt
            calls = len(s.takeovers)
            decide(tools, **decision)
            with self.assertRaises(composition().InputError):
                act(tools, stale)
            self.assertEqual(s.task.take_action_cnt, before)
            self.assertEqual(len(s.takeovers), calls)
            self.assertEqual(s.model.conditioner.successor_calls, [])

    def test_premature_terminal_can_be_rejected_before_agent_approval(self):
        from test_semantic_candidate_reuse import candidate_session

        with candidate_session(owner="system0", candidate="task_completed") as s:
            before = deepcopy(s._condition_summary())
            with patch.object(
                s,
                "run_until_event",
                side_effect=lambda **kw: dict(result=None, packet=s.packet),
            ):
                s.repair_semantics(
                    request_id=s.request_id,
                    reason="Current RGB does not confirm completion",
                    evidence=evidence(s),
                    next_text=before["current_subtask"],
                    completed=before["approved_completed_subtasks"],
                    advance=False,
                )
            self.assertFalse(s.finished)
            self.assertIsNone(s.task_completion_review)
            self.assertEqual(
                s._condition_summary()["current_subtask"], before["current_subtask"]
            )
            self.assertEqual(s.model.conditioner.successor_calls, [])

    def test_terminal_local_failures_can_still_earn_normal_direct_recovery(self):
        with transaction() as (s, tools):
            ready(s, tools, terminal=True)
            for index in range(2):
                response = mixed_response(s, "eef", 2)
                response["assessment"].update(
                    intent_status="misaligned", execution_status="failed"
                )
                response["target"]["left"]["position"][0] += 0.01
                if requests_press_intent(s.packet, "eef"):
                    response["press_arms"] = []
                packet = act(tools, response)
                self.assertEqual(s.owner, "system0")
                self.assertEqual("takeover" in packet["allowed_decisions"], index == 1)
            response = mixed_response(s, "takeover")
            response["reason"] = "repeated_local_failure"
            response["evidence"] = evidence(s)
            response["assessment"].update(
                execution_status="failed", intent_status="misaligned"
            )
            act(tools, response)
            self.assertEqual(s.owner, "gpt")
            self.assertFalse(s.takeover["completed"])

    def test_press_transition_cannot_replace_actuation_with_contact_and_retreat(self):
        with transaction() as (s, tools):
            decision = ready(s, tools)
            scope = s._mixed_grasp
            scope["goals"] = {"left": "press"}
            scope["press_motion"] = {
                "left": dict(descended=True, retreated=True, anchor_z=0.0)
            }
            tools._packet(
                dict(result=None, packet=s.publish("Press completion review"))
            )
            decision.pop("release_outcomes")
            decision["assessment"]["execution_evidence"] = (
                "The tool contacted the target and withdrew."
            )
            before = snapshot(s)
            with self.assertRaises(composition().InputError):
                decide(tools, **decision)
            self.assertEqual(snapshot(s), before)
            self.assertIsNotNone(s._mixed_grasp)
            self.assertFalse(s.transition_acceptances)


if __name__ == "__main__":
    unittest.main()
