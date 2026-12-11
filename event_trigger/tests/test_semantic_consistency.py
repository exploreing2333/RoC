"""Goal, completed memory and policy candidates share one evidenced commit."""

from copy import deepcopy
import unittest

from support import composition, evidence, mixed_response
from test_successor_recurrence import (
    transaction,
    act,
    complete_response,
    handoff_response,
    snapshot,
)
from test_successor_correction import choose, query_three, CORRECTED
from test_completion_query_boundaries import unexecuted_window
from event_trigger.policy_agent.robodojo.io import ControllerContractError
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class SemanticConsistencyTests(unittest.TestCase):
    def test_rejected_unchanged_successor_cannot_be_accepted_by_schema_or_host(self):
        with transaction() as (s, tools):
            query_three(s, tools)
            ticket = DecisionTicket(
                tools.request, composition().tool_specs(hybrid_direct=True)
            )
            self.assertNotIn("handoff", ticket.branches)
            self.assertNotIn(
                "rejected_candidates", tools.request["successor_after_completion"]
            )
            before = snapshot(s)
            with self.assertRaises(composition().InputError):
                act(tools, handoff_response(s))
            self.assertEqual(snapshot(s), before)
            raw = handoff_response(s)
            raw.pop("mode")
            raw.pop("press_arms")
            with self.assertRaises(ValueError):
                s.handoff(**raw)
            self.assertEqual(snapshot(s), before)
            self.assertEqual(s.task.take_action_cnt, 0)
            self.assertEqual(len(s.model.conditioner.successor_calls), 3)

    def test_new_provider_content_after_rejection_remains_acceptable(self):
        with transaction() as (s, tools):
            act(tools, complete_response(s))
            s.model.conditioner.successor_text = CORRECTED
            choose(
                tools, mode="retry_successor", reason="The old successor is unsuitable"
            )
            self.assertIn("handoff", tools.request["allowed_decisions"])
            choose(
                tools,
                mode="handoff",
                reason="The new successor matches visible remaining work",
                press_arms=[],
            )
            self.assertEqual(s._condition_summary()["current_subtask"], CORRECTED)
            self.assertEqual(len(s.model.conditioner.successor_calls), 2)

    def test_successor_query_id_and_formatting_do_not_erase_rejection(self):
        with transaction() as (s, tools):
            act(tools, complete_response(s))
            current = s.awaiting_successor["proposal"]["candidate_subtask"]
            s.model.conditioner.successor_text = "  " + current.upper() + "  "
            choose(tools, mode="retry_successor", reason="The successor is unsuitable")
            self.assertNotIn("handoff", tools.request["allowed_decisions"])

    def test_unchanged_goal_uses_memory_repair_without_retargeting(self):
        with unexecuted_window() as (s, tools):
            active = s._condition_summary()
            before = snapshot(s)
            with self.assertRaises(composition().InputError):
                choose(
                    tools,
                    mode="repair_semantics",
                    reason="No goal change",
                    current_subtask=active["current_subtask"],
                    completed=active["approved_completed_subtasks"],
                    press_arms=[],
                )
            self.assertEqual(snapshot(s), before)

    def test_terminal_reconsideration_still_requires_explicit_whole_task_review(self):
        with transaction(successor="task_completed") as (s, tools):
            act(tools, complete_response(s))
            choose(tools, mode="retry_successor", reason="Completion remains uncertain")
            self.assertIn("verify_completion", tools.request["allowed_decisions"])
            self.assertNotIn("handoff", tools.request["allowed_decisions"])

    def test_active_goal_repair_preserves_memory_and_replans_without_completion_or_motion(
        self,
    ):
        with unexecuted_window() as (s, tools):
            active = deepcopy(s._condition_summary())
            old_request = s.request_id
            old_proposal = deepcopy(s.packet["system0_proposal"])
            old_step, old_inferences = s.task.take_action_cnt, s.model.inference_count
            old_memory_version = s.memory_version
            choose(
                tools,
                mode="repair_semantics",
                reason="The active target conflicts with the required order",
                current_subtask=CORRECTED,
                completed=active["approved_completed_subtasks"],
                press_arms=[],
            )
            now = s._condition_summary()
            self.assertEqual(now["current_subtask"], CORRECTED)
            self.assertEqual(
                now["approved_completed_subtasks"],
                active["approved_completed_subtasks"],
            )
            self.assertEqual(now["committed_idx"], active["committed_idx"])
            self.assertEqual(s.memory_version, old_memory_version + 1)
            self.assertEqual(s.task.take_action_cnt, old_step)
            self.assertEqual(s.model.inference_count, old_inferences + 1)
            generated = s.model.generated_conditions[-1]
            self.assertEqual(generated.current_subtask, CORRECTED)
            self.assertEqual(
                generated.execution_history, active["approved_completed_subtasks"]
            )
            self.assertEqual(s.model.conditioner.successor_calls, [])
            self.assertNotEqual(s.request_id, old_request)
            self.assertNotEqual(
                s.packet["system0_proposal"]["proposal_id"], old_proposal["proposal_id"]
            )
            self.assertEqual(s.current_goal_corrections[-1]["status"], "committed")
            self.assertEqual(
                tools.request["system05"]["current_subtask_source"],
                "gpt_current_goal_correction",
            )
            self.assertFalse(s.completion_events)
            self.assertTrue(
                any(
                    x["event"] == "cancel_unexecuted_for_goal_repair"
                    for x in s.mixed_grasp_events
                )
            )

    def test_stale_goal_repair_cannot_allocate_memory_or_change_state(self):
        with unexecuted_window() as (s, tools):
            before = (snapshot(s), deepcopy(s.current_goal_corrections))
            with self.assertRaises(ValueError):
                s.repair_semantics(
                    request_id="stale",
                    reason="Correct the target",
                    evidence=evidence(s),
                    next_text=CORRECTED,
                    completed=s._condition_summary()["approved_completed_subtasks"],
                    advance=False,
                )
            self.assertEqual((snapshot(s), s.current_goal_corrections), before)

    def test_unexecuted_goal_repair_binds_new_press_metadata_to_the_corrected_goal(
        self,
    ):
        with unexecuted_window() as (s, tools):
            from test_successor_recurrence import PRESS

            choose(
                tools,
                mode="repair_semantics",
                reason="The visible next operation is the control press",
                current_subtask=PRESS,
                completed=s._condition_summary()["approved_completed_subtasks"],
                press_arms=["right"],
            )
            self.assertEqual(s._press_profile["goal"], s._operation_goal())
            self.assertEqual(s._press_arms(), {"right"})
            self.assertEqual(s.task.take_action_cnt, 1)

    def test_goal_repair_cannot_append_or_rewrite_completed_facts(self):
        with unexecuted_window() as (s, tools):
            active = deepcopy(s._condition_summary())
            memories = [
                active["approved_completed_subtasks"] + [active["current_subtask"]],
                [CORRECTED] * len(active["approved_completed_subtasks"]),
            ]
            for memory in memories:
                before = (
                    snapshot(s),
                    s.memory_version,
                    deepcopy(s.current_goal_corrections),
                )
                with (
                    self.subTest(memory=memory),
                    self.assertRaises(composition().InputError),
                ):
                    choose(
                        tools,
                        mode="repair_semantics",
                        reason="Revise the unfinished goal only",
                        current_subtask=CORRECTED,
                        completed=memory,
                        press_arms=[],
                    )
                self.assertEqual(
                    (snapshot(s), s.memory_version, s.current_goal_corrections), before
                )

    def test_executed_interaction_cannot_be_erased_by_goal_repair(self):
        with unexecuted_window() as (s, tools):
            act(tools, mixed_response(s, "approve", steps=1))
            ticket = DecisionTicket(
                tools.request, composition().tool_specs(hybrid_direct=True)
            )
            self.assertNotIn(
                "current_subtask", ticket.branches["repair_semantics"]["properties"]
            )
            active = s._condition_summary()
            before = (snapshot(s), s.memory_version)
            with self.assertRaises(ValueError):
                s.repair_semantics(
                    request_id=s.request_id,
                    reason="Change the goal",
                    evidence=evidence(s),
                    next_text=CORRECTED,
                    completed=active["approved_completed_subtasks"],
                    advance=False,
                )
            self.assertEqual((snapshot(s), s.memory_version), before)

    def test_wrong_provider_commit_stops_before_policy_replan_or_motion(self):
        with unexecuted_window() as (s, tools):
            original = s.model.conditioner.repair_semantic_state

            def wrong_commit(**kwargs):
                value = original(**kwargs)
                value.current_subtask = "An unapproved provider target"
                return value

            s.model.conditioner.repair_semantic_state = wrong_commit
            step, count = s.task.take_action_cnt, s.model.inference_count
            with self.assertRaises(ControllerContractError):
                choose(
                    tools,
                    mode="repair_semantics",
                    reason="Fix the active goal",
                    current_subtask=CORRECTED,
                    completed=s._condition_summary()["approved_completed_subtasks"],
                    press_arms=[],
                )
            self.assertEqual(s.task.take_action_cnt, step)
            self.assertEqual(s.model.inference_count, count)
            self.assertEqual(s.current_goal_corrections[-1]["status"], "unconfirmed")
