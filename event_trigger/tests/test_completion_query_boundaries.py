"""Whole-stage completion can cancel obsolete, unexecuted interaction intent."""

from contextlib import contextmanager
from copy import deepcopy
import unittest

from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket

from support import composition, evidence
from test_combined_semantic_review import decide
from test_successor_recurrence import (
    transaction,
    complete_response,
    snapshot,
    PICK,
    PLACE,
    PRESS,
)


@contextmanager
def unexecuted_window():
    with transaction(past=(PRESS, PICK, PRESS, PICK)) as (session, tools):
        # Record a genuine synthetic ACK so the public history packer has a
        # complete episode before this later unexecuted candidate appears.
        reply = session.run_gpt_eef(
            dict(
                mode="eef",
                request_id=session.request_id,
                steps=1,
                reason="Earlier measured clearance observation",
                target={
                    arm: dict(
                        position=list(pose["position"]),
                        quaternion_wxyz=list(pose["quaternion_wxyz"]),
                    )
                    for arm, pose in session._eef_summary().items()
                },
            )
        )
        tools._packet(reply)
        session.owner, session.takeover = "system0", None
        session._discard_system0_suffix()
        session.native.last_obs = session.native.observation()
        session._prepare_fresh_system0_proposal()
        for action in session.model.pending_actions:
            action[13] = 1.0
        # A previous release remains a fact. The fresh candidate proposes a
        # closing cycle, which is still unexecuted and proves no new contact.
        session._released_grasp_arms["left"] = session._operation_goal()
        session._press_profile = dict(goal=session._operation_goal(), arms=())
        session._next_event = session._operation_event()
        session._next_event["additional_events"] = [
            dict(
                type="HIGH_NO_TRANSITION_REVIEW",
                layer="SUBTASK",
                blocking=True,
                evidence={"source": "synthetic numeric progress"},
            )
        ]
        tools._packet(
            dict(
                result=None,
                packet=session.publish("Current stage complete; new intent unexecuted"),
            )
        )
        yield session, tools


def boundary_snapshot(session):
    return dict(
        transaction=snapshot(session),
        scope=deepcopy(session._mixed_grasp),
        acquired=set(session._acquired_grasp_arms),
        released=deepcopy(session._released_grasp_arms),
        mixed_events=deepcopy(session.mixed_grasp_events),
        pending=deepcopy(session._pending_transition()),
        collects=session.model.collect_calls,
        submissions=deepcopy(session.model.progress_submissions),
        memory_repair=session._memory_repair_scope,
        cancellation=deepcopy(getattr(session, "_completion_cancel_scope", None)),
    )


class CompletionQueryBoundaryTests(unittest.TestCase):
    def test_completed_stage_cancels_new_intent_without_motion_contact_claim_or_event_loss(
        self,
    ):
        with unexecuted_window() as (session, tools):
            packet = tools.request
            self.assertIsNone(session._pending_transition())
            self.assertEqual(packet["mixed_control"]["goals"], {"left": "acquire"})
            self.assertEqual(
                packet["mixed_control"]["entry_step_id"], packet["step_id"]
            )
            self.assertIn("complete_subtask", packet["allowed_decisions"])
            self.assertNotIn("keep_system0", packet["allowed_decisions"])
            ticket = DecisionTicket(
                packet, composition().tool_specs(hybrid_direct=True)
            )
            self.assertEqual(
                set(ticket.branches["complete_subtask"]["properties"]),
                {
                    "mode",
                    "reason",
                    "entire_subtask_complete",
                    "requirements",
                    "completed",
                    "carry_forward",
                },
            )
            self.assertNotIn(
                "carry_forward", ticket.branches["complete_subtask"]["required"]
            )
            original = deepcopy(session._condition_summary())
            released = deepcopy(session._released_grasp_arms)
            before = snapshot(session)
            completed = original["approved_completed_subtasks"] + [
                original["current_subtask"]
            ]
            result = decide(
                tools,
                mode="complete_subtask",
                reason="The whole canonical goal is complete; the proposed reacquisition is obsolete",
                entire_subtask_complete=True,
                completed=completed,
                requirements=[
                    dict(
                        description="Placement, release and clearance are verified in actual images",
                        satisfied=True,
                    )
                ],
            )
            self.assertEqual(session.task.take_action_cnt, before["acks"][0])
            self.assertEqual(session.task.scene.physics_steps, before["acks"][1])
            self.assertEqual(session.model.inference_count, before["cursors"][1])
            self.assertEqual(session._condition_summary(), original)
            self.assertEqual(session._released_grasp_arms, released)
            self.assertEqual(session._acquired_grasp_arms, set())
            self.assertIsNone(session._mixed_grasp)
            self.assertEqual(len(session.model.pending_actions), 0)
            self.assertIsNone(session._system0_preview_prepared_for)
            self.assertEqual(
                [row["event"] for row in session.mixed_grasp_events],
                ["enter", "cancel_unexecuted_for_completion"],
            )
            self.assertNotIn("acquired_arms", session.mixed_grasp_events[-1])
            self.assertEqual(
                session.model.conditioner.memory_calls[-1]["completed_subtasks"],
                original["approved_completed_subtasks"],
            )
            self.assertEqual(
                session.model.conditioner.successor_calls[-1]["completed_subtasks"],
                completed,
            )
            self.assertEqual(len(session.model.conditioner.successor_calls), 1)
            self.assertEqual(
                session.awaiting_successor["completed"],
                [PRESS, PICK, PRESS, PICK, PLACE],
            )
            self.assertEqual(
                result["allowed_decisions"],
                ["handoff", "retry_successor", "withdraw_completion"],
            )
            self.assertNotIn("mixed_control", result)
            self.assertTrue(session.current_event["blocking"])
            self.assertEqual(
                session.current_event["additional_events"][0]["type"],
                "HIGH_NO_TRANSITION_REVIEW",
            )
            self.assertEqual(session.model.conditioner.repair_calls, [])
            self.assertEqual(session.completion_events, [])

    def test_invalid_completion_leaves_request_window_memory_and_motion_untouched(self):
        with unexecuted_window() as (session, _):
            valid = complete_response(session)
            valid.pop("mode")
            cases = [
                dict(request_id="obsolete"),
                dict(reason=""),
                dict(completed=valid["completed"][:-1]),
                dict(completed=valid["completed"] + [PLACE]),
            ]
            cases += [
                dict(evidence=dict(valid["evidence"], **field))
                for field in (
                    dict(entire_subtask_complete=False),
                    dict(instance_id="obsolete"),
                    dict(observation_paths=[]),
                    dict(requirements=[]),
                    dict(
                        requirements=[
                            dict(description="Release unresolved", satisfied=False)
                        ]
                    ),
                )
            ]
            for fields in cases:
                with self.subTest(fields=fields):
                    before = boundary_snapshot(session)
                    with self.assertRaises(ValueError):
                        session.complete_subtask(**dict(valid, **fields))
                    self.assertEqual(boundary_snapshot(session), before)

    def test_new_history_cannot_cancel_window_under_stale_stage_identity(self):
        with unexecuted_window() as (session, _):
            valid = complete_response(session)
            valid.pop("mode")
            before = boundary_snapshot(session)

            def drain():
                session.model._latest_progress_condition.current_subtask = PRESS

            session.model._collect_completed_progress = drain
            with self.assertRaises(ValueError):
                session.complete_subtask(**valid)
            after = boundary_snapshot(session)
            for key in ("scope", "acquired", "released", "mixed_events", "pending"):
                self.assertEqual(after[key], before[key])
            for key in (
                "acks",
                "queue",
                "request",
                "resolved",
                "reviews",
                "provider",
                "memory_version",
            ):
                self.assertEqual(after["transaction"][key], before["transaction"][key])

    def test_started_interaction_still_requires_its_physical_outcome(self):
        with unexecuted_window() as (session, tools):
            session._mixed_grasp["entry_step_id"] -= 1
            session._mixed_grasp["goals"] = {"left": "press"}
            session._mixed_grasp["press_motion"] = {
                "left": dict(descended=True, retreated=False)
            }
            tools._packet(
                dict(
                    result=None, packet=session.publish("Press motion still unresolved")
                )
            )
            self.assertNotIn("complete_subtask", tools.request["allowed_decisions"])
            response = complete_response(session)
            response.pop("mode")
            before = boundary_snapshot(session)
            with self.assertRaisesRegex(ValueError, "executed interaction"):
                session.complete_subtask(**response)
            self.assertEqual(boundary_snapshot(session), before)

    def test_repair_schema_and_raw_host_reject_appending_current_before_mutation(self):
        with unexecuted_window() as (session, tools):
            ticket = DecisionTicket(
                tools.request, composition().tool_specs(hybrid_direct=True)
            )
            shape = ticket.branches["repair_semantics"]["properties"]["completed"]
            self.assertEqual((shape["minItems"], shape["maxItems"]), (4, 4))
            active = session._condition_summary()
            invalid = active["approved_completed_subtasks"] + [
                active["current_subtask"]
            ]
            before = boundary_snapshot(session)
            with self.assertRaises(composition().InputError):
                ticket.bind(
                    dict(
                        mode="repair_semantics",
                        reason="Current goal is complete",
                        completed=invalid,
                    ),
                    tools.request,
                )
            self.assertEqual(boundary_snapshot(session), before)
            response = dict(
                mode="repair_semantics",
                request_id=session.request_id,
                advance=False,
                reason="Current goal is complete",
                evidence=evidence(session),
                completed=invalid,
            )
            with self.assertRaises(composition().InputError):
                tools.act(str(tools.observation_path), response)
            self.assertEqual(boundary_snapshot(session), before)

    def test_invalid_repair_types_counts_and_blank_entries_cannot_reach_provider(self):
        with unexecuted_window() as (session, _):
            active = session._condition_summary()
            for memory in (
                None,
                [],
                [PICK] * 3,
                [PICK] * 5,
                [PICK, "", PRESS, PICK],
                [PICK, "  ", PRESS, PICK],
                [PICK, 7, PRESS, PICK],
                (PICK,) * 4,
            ):
                with self.subTest(memory=memory):
                    before = boundary_snapshot(session)
                    with self.assertRaises(ValueError):
                        session.repair_semantics(
                            request_id=session.request_id,
                            reason="Correct only past memory",
                            evidence=evidence(session),
                            next_text=active["current_subtask"],
                            completed=memory,
                            advance=False,
                        )
                    self.assertEqual(boundary_snapshot(session), before)

    def test_past_memory_remains_editable_with_repeated_labels_and_unchanged_current_stage(
        self,
    ):
        with unexecuted_window() as (session, tools):
            active = deepcopy(session._condition_summary())
            before = session.task.take_action_cnt
            # An earlier occurrence may share the current label. Count and
            # order distinguish occurrences; banning a label would be wrong.
            corrected = [active["current_subtask"], PICK, PRESS, PICK]
            decide(
                tools,
                mode="repair_semantics",
                reason="Correct the first prior occurrence from actual history",
                completed=corrected,
            )
            after = session._condition_summary()
            self.assertEqual(after["current_subtask"], active["current_subtask"])
            self.assertEqual(after["committed_idx"], active["committed_idx"])
            self.assertEqual(after["approved_completed_subtasks"], corrected)
            self.assertEqual(session.task.take_action_cnt, before)
            self.assertEqual(session.model.conditioner.successor_calls, [])
            self.assertEqual(session._mixed_grasp["goals"]["left"], "acquire")
            self.assertFalse(
                any(
                    row["event"] == "cancel_unexecuted_for_completion"
                    for row in session.mixed_grasp_events
                )
            )


if __name__ == "__main__":
    unittest.main()
