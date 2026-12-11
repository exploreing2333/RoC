"""Bounded semantic fallback, followed by ordinary provider-driven transitions."""

from copy import deepcopy
from concurrent.futures import Future
import json
import unittest

from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket

if __package__:
    from .support import composition, evidence
    from .test_successor_recurrence import (
        transaction,
        act,
        complete_response,
        handoff_response,
        snapshot,
        PICK,
        PLACE,
        PRESS,
    )
else:
    from support import composition, evidence
    from test_successor_recurrence import (
        transaction,
        act,
        complete_response,
        handoff_response,
        snapshot,
        PICK,
        PLACE,
        PRESS,
    )

CORRECTED = "Move the selected item to the next indicated compartment."


def choose(tools, **decision):
    ticket = DecisionTicket(tools.request, composition().tool_specs(hybrid_direct=True))
    return act(tools, ticket.bind(decision, tools.request))


def query_three(session, tools):
    act(tools, complete_response(session))
    while session.awaiting_successor["query_attempts"] < 3:
        choose(
            tools,
            mode="retry_successor",
            reason="The successor conflicts with the observed required order",
        )


class SuccessorCorrectionTests(unittest.TestCase):
    def test_invalid_completion_ack_can_be_repaired_without_changing_a_valid_next_goal(
        self,
    ):
        with transaction(
            metadata={"memory_update": "A different uncompleted operation"}
        ) as (session, tools):
            query_three(session, tools)
            choose(
                tools,
                mode="correct_successor",
                current_subtask=PICK,
                reason="The proposed next goal is suitable but its completion acknowledgement is wrong",
                press_arms=[],
            )
            self.assertEqual(session._condition_summary()["current_subtask"], PICK)
            self.assertEqual(session.successor_corrections[-1]["memory_update"], PLACE)

    def test_third_proposal_offers_correction_without_an_extra_review_or_query(self):
        with transaction() as (session, tools):
            act(tools, complete_response(session))
            for attempts in (1,):
                self.assertEqual(
                    tools.request["successor_after_completion"]["query_attempts"],
                    attempts,
                )
                self.assertNotIn(
                    "correct_successor", tools.request["allowed_decisions"]
                )
                choose(
                    tools,
                    mode="retry_successor",
                    reason="Reject the incorrect next operation",
                )
            self.assertEqual(session.awaiting_successor["query_attempts"], 3)
            self.assertEqual(len(session.awaiting_successor["reused_rejections"]), 1)
            self.assertEqual(
                tools.request["allowed_decisions"],
                ["correct_successor", "withdraw_completion"],
            )
            schema = DecisionTicket(
                tools.request, composition().tool_specs(hybrid_direct=True)
            )
            self.assertEqual(
                set(schema.branches["correct_successor"]["properties"]),
                {
                    "mode",
                    "reason",
                    "current_subtask",
                    "press_arms",
                    "press_preparation_arms",
                    "loading_directions",
                    "final_policy_stage",
                    "carry_forward",
                },
            )
            self.assertNotIn(
                "carry_forward", schema.branches["correct_successor"]["required"]
            )
            self.assertNotIn(
                "press_preparation_arms",
                schema.branches["correct_successor"]["required"],
            )
            self.assertNotIn(
                "loading_directions", schema.branches["correct_successor"]["required"]
            )
            before = snapshot(session)
            with self.assertRaises(composition().InputError):
                act(
                    tools,
                    dict(
                        mode="retry_successor",
                        request_id=session.request_id,
                        reason="An unchanged fourth query is not allowed",
                        evidence=evidence(session),
                    ),
                )
            self.assertEqual(snapshot(session), before)
            choose(
                tools,
                mode="correct_successor",
                current_subtask=CORRECTED,
                reason="The unchanged rejected successor still conflicts with the instruction",
                press_arms=[],
            )
            self.assertEqual(session.model.inference_count, 2)
            self.assertEqual(len(session.model.conditioner.successor_calls), 3)
            self.assertEqual(len(session.successor_corrections), 1)

    def test_correct_then_complete_and_accept_next_real_successor_for_both_owners(self):
        for owner in ("system0", "gpt"):
            with self.subTest(owner=owner), transaction() as (session, tools):
                if owner == "system0":
                    session.owner, session.takeover = "system0", None
                    tools._packet(
                        dict(
                            result=None,
                            packet=session.publish(
                                "System0 completed the current stage"
                            ),
                        )
                    )
                initial = deepcopy(session._condition_summary())
                query_three(session, tools)
                stale = handoff_response(session)
                memory = list(session.awaiting_successor["completed"])
                session._trend_identity = ("old-stage",)
                future = Future()
                future.set_result(None)
                session.model._progress_futures[0] = future
                session.model.conditioner.pending_transition = {
                    "proposal_id": "old-pending"
                }
                packet = choose(
                    tools,
                    mode="correct_successor",
                    current_subtask=CORRECTED,
                    reason="Current instruction and RGB identify a different next operation",
                    press_arms=[],
                )
                active = session._condition_summary()
                self.assertEqual(active["current_subtask"], CORRECTED)
                self.assertEqual(active["committed_idx"], initial["committed_idx"] + 1)
                self.assertEqual(active["approved_completed_subtasks"], memory)
                self.assertNotIn(CORRECTED, memory)
                self.assertEqual(session.memory_version, 2)
                self.assertEqual(session.owner, "system0")
                self.assertIsNone(session.takeover)
                self.assertIsNone(session.awaiting_successor)
                self.assertIsNone(session.model.conditioner.pending_transition)
                self.assertIsNone(session._trend_identity)
                self.assertEqual(session.model._progress_futures, {})
                self.assertEqual(session.task.take_action_cnt, 0)
                self.assertEqual(len(session.model.pending_actions), 32)
                self.assertEqual(session.model.inference_count, 2)
                self.assertEqual(
                    session.model.generated_conditions[-1].current_subtask, CORRECTED
                )
                self.assertEqual(
                    session.model.generated_conditions[-1].execution_history, memory
                )
                self.assertEqual(
                    packet["system05"]["current_subtask_source"],
                    "gpt_semantic_correction",
                )
                record = json.loads(
                    (session.output / "successor_corrections.json").read_text()
                )[0]
                self.assertEqual(record["status"], "committed")
                self.assertEqual(record["memory_update"], PLACE)
                self.assertEqual(record["rejected_proposal"]["candidate_subtask"], PICK)
                self.assertEqual(record["current_subtask"], CORRECTED)
                before = snapshot(session)
                with self.assertRaises(composition().InputError):
                    act(tools, stale)
                self.assertEqual(snapshot(session), before)

                # The corrected goal uses the ordinary completion/query path.
                # Its current text and factual memory reach the same provider.
                # Supply the next synthetic completed-stage observation after
                # its interaction window; this fixture does not model objects.
                session._mixed_grasp = None
                session._next_event = dict(
                    type="HIGH_NO_TRANSITION_REVIEW",
                    layer="SUBTASK",
                    blocking=True,
                    evidence={},
                )
                tools._packet(
                    dict(
                        result=None,
                        packet=session.publish("Synthetic next-stage completion"),
                    )
                )
                session.model.conditioner.successor_text = PICK
                act(tools, complete_response(session))
                pending = session.awaiting_successor
                self.assertEqual(pending["query_attempts"], 1)
                self.assertEqual(pending["proposal"]["from_subtask"], CORRECTED)
                self.assertEqual(pending["completed"], memory + [CORRECTED])
                act(tools, handoff_response(session))
                final = session._condition_summary()
                self.assertEqual(final["current_subtask"], PICK)
                self.assertEqual(final["committed_idx"], initial["committed_idx"] + 2)
                self.assertEqual(
                    final["approved_completed_subtasks"], memory + [CORRECTED]
                )
                self.assertNotIn("current_subtask_source", tools.request["system05"])
                self.assertEqual(session.model.inference_count, 3)
                self.assertEqual(len(session.model.conditioner.successor_calls), 4)

    def test_invalid_corrections_cannot_mutate_stage_memory_or_motion(self):
        with transaction() as (session, tools):
            query_three(session, tools)
            valid = dict(
                mode="correct_successor",
                request_id=session.request_id,
                proposal_id=session.awaiting_successor["proposal"]["proposal_id"],
                reason="Correct an unsuitable successor",
                evidence=evidence(session),
                current_subtask=CORRECTED,
                press_arms=[],
            )
            cases = [
                dict(current_subtask=x)
                for x in ("", "task_completed", "stage_completed", PICK, PLACE)
            ]
            cases += [dict(proposal_id="stale"), dict(request_id="stale")]
            for fields in cases:
                with self.subTest(fields=fields):
                    before = snapshot(session)
                    with self.assertRaises(composition().InputError):
                        act(tools, dict(valid, **fields))
                    self.assertEqual(snapshot(session), before)
                    self.assertEqual(session.successor_corrections, [])
            session._initial_joint_return_status = dict(verified=False)
            before = snapshot(session)
            with self.assertRaises(composition().InputError):
                act(tools, valid)
            self.assertEqual(snapshot(session), before)

    def test_press_intent_binds_corrected_goal_and_premature_transition_can_clear(self):
        with transaction() as (session, tools):
            query_three(session, tools)
            choose(
                tools,
                mode="correct_successor",
                current_subtask=PRESS,
                reason="The required next operation is a button press",
                press_arms=["right"],
            )
            self.assertEqual(session._press_profile["goal"], session._operation_goal())
            self.assertEqual(session._press_arms(), {"right"})
            active = deepcopy(session._condition_summary())
            session.model.conditioner.pending_transition = dict(
                proposal_id="too-early",
                from_committed_idx=active["committed_idx"],
                to_committed_idx=active["committed_idx"] + 1,
                from_subtask=PRESS,
                candidate_subtask=PICK,
            )
            session._next_event = session._submission_event()
            tools._packet(
                dict(result=None, packet=session.publish("Premature provider proposal"))
            )
            # The declared effector is already bound to this active stage.
            # Repeating it would add an unrequested field to the new mixed review.
            choose(
                tools,
                mode="repair_semantics",
                reason="The current press is not physically complete",
                completed=active["approved_completed_subtasks"],
            )
            self.assertEqual(session._press_arms(), {"right"})
            self.assertIsNone(session.model.conditioner.pending_transition)
            self.assertEqual(session._condition_summary()["current_subtask"], PRESS)
            self.assertEqual(
                session._condition_summary()["committed_idx"], active["committed_idx"]
            )
            self.assertEqual(
                session._condition_summary()["approved_completed_subtasks"],
                active["approved_completed_subtasks"],
            )
