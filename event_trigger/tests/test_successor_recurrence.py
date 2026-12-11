"""Real completion/successor transactions with synthetic robot and providers."""

from contextlib import contextmanager
from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from .support import (
        composed_tools_double,
        composition,
        condition,
        evidence,
        session_double,
    )
else:
    from support import (
        composed_tools_double,
        composition,
        condition,
        evidence,
        session_double,
    )


PICK = "Pick up two blocks."
PLACE = "Place the blocks into the basket."
PRESS = "Press the middle button one time."


@contextmanager
def transaction(
    current=PLACE,
    past=("Prepare the workspace.", PICK),
    successor=PICK,
    metadata=None,
    pause_after_commit=True,
):
    with TemporaryDirectory() as root:
        session = session_double(root)
        del session.publish
        provider = session.model.conditioner
        provider.current = session.model._latest_progress_condition = condition(
            current, past, len(past)
        )
        provider.successor_text = successor
        provider.successor_metadata = metadata or {}
        session._prepare_fresh_system0_proposal()
        session.owner = "gpt"
        session.owner_epoch += 1
        active = session._condition_summary()
        session.takeover = dict(
            instance_id=active["instance_id"],
            text=current,
            committed_idx=active["committed_idx"],
            takeover_id="synthetic-takeover",
        )
        measured = session.native.controller.entity.get_qpos()
        session._initial_arm_qpos = {
            arm: measured[ids].copy()
            for arm, ids in session.native.controller.ids.items()
        }
        session._initial_joint_return_status = dict(verified=True)
        session._next_event = dict(
            type="GPT_DIRECT_REVIEW", layer="ACTION", blocking=True, evidence={}
        )
        session.publish(
            "Synthetic whole-goal completion with arms at their measured initial pose"
        )
        if pause_after_commit:
            delegate = session.run_until_event

            def observe_commit_boundary(**kwargs):
                # Inspect the atomic commit before its ordinary policy continuation.
                # This boundary must not depend on an incidental acquisition cue.
                if (session.current_event or {}).get("type") in {
                    "SEMANTIC_COMMIT_HANDOFF",
                    "COMPLETION_HANDOFF",
                }:
                    return dict(result=None, packet=session.packet)
                return delegate(**kwargs)

            session.run_until_event = observe_commit_boundary
        tools = composed_tools_double(session)
        yield session, tools


def complete_response(session):
    active = session._condition_summary()
    return dict(
        mode="complete_subtask",
        request_id=session.request_id,
        reason="The entire approved stage is complete in the synthetic observations",
        evidence=evidence(
            session,
            instance_id=active["instance_id"],
            entire_subtask_complete=True,
            requirements=[
                dict(
                    description="Every clause of the approved stage is satisfied",
                    satisfied=True,
                )
            ],
        ),
        completed=active["approved_completed_subtasks"] + [active["current_subtask"]],
    )


def handoff_response(session):
    proposal = session.awaiting_successor["proposal"]
    return dict(
        mode="handoff",
        request_id=session.request_id,
        reason="Approve the actual current System0.5 successor and completed memory",
        evidence=evidence(session),
        proposal_id=proposal["proposal_id"],
        press_arms=["left"] if proposal["candidate_subtask"] == PRESS else [],
    )


def act(tools, response):
    return tools.act(str(tools.observation_path), response)


def snapshot(session):
    provider = session.model.conditioner
    return dict(
        acks=(session.task.take_action_cnt, session.task.scene.physics_steps),
        actions=[a.tolist() for a in session.task.actuator_calls],
        measured=session.native.controller.entity.get_qpos().tolist(),
        queue=[a.tolist() for a in session.model.pending_actions],
        cursors=(
            session.model.step_count,
            session.model.inference_count,
            len(session.model.observations),
        ),
        active=deepcopy(session._condition_summary()),
        owner=(session.owner, session.owner_epoch),
        pending=deepcopy(session.awaiting_successor),
        memory_version=session.memory_version,
        provider=deepcopy(
            (provider.memory_calls, provider.successor_calls, provider.repair_calls)
        ),
        request=session.request_id,
        resolved=set(session._resolved_request_ids),
        reviews=len(session.history),
        completions=deepcopy(session.completion_events),
    )


class SuccessorRecurrenceTests(unittest.TestCase):
    def test_press_handoff_delegates_closing_preparation_without_an_acquisition_review(
        self,
    ):
        with transaction(successor=PRESS, pause_after_commit=False) as (session, tools):
            act(tools, complete_response(session))
            response = handoff_response(session)
            response["press_preparation_arms"] = ["left", "right"]
            act(tools, response)
            self.assertGreater(session.task.take_action_cnt, 0)
            self.assertEqual(session._condition_summary()["current_subtask"], PRESS)
            self.assertFalse(
                any(
                    e["event"] == "enter" and "acquire" in e["scope"]["goals"].values()
                    for e in session.mixed_grasp_events
                )
            )

    def assert_rejected_unchanged(self, session, tools, response):
        before = snapshot(session)
        with self.assertRaises(composition().InputError):
            act(tools, response)
        self.assertEqual(snapshot(session), before)
        self.assertEqual(
            (session.task.take_action_cnt, session.task.scene.physics_steps), (0, 0)
        )

    def assert_committed_fresh(
        self, session, before, expected_text, expected_memory, old_queue
    ):
        active = session._condition_summary()
        self.assertEqual(active["current_subtask"], expected_text)
        self.assertEqual(active["approved_completed_subtasks"], expected_memory)
        self.assertEqual(active["committed_idx"], before["committed_idx"] + 1)
        self.assertNotEqual(active["instance_id"], before["instance_id"])
        self.assertEqual(session.owner, "system0")
        self.assertIsNone(session.takeover)
        self.assertIsNone(session.awaiting_successor)
        self.assertEqual(
            (session.task.take_action_cnt, session.task.scene.physics_steps), (0, 0)
        )
        self.assertEqual(len(session.model.pending_actions), 32)
        self.assertEqual(session.model.inference_count, 2)
        self.assertEqual(
            session.model.generated_conditions[-1].current_subtask, expected_text
        )
        self.assertEqual(
            session.model.generated_conditions[-1].execution_history, expected_memory
        )
        self.assertFalse(np.array_equal(session.model.pending_actions[0], old_queue[0]))
        self.assertEqual(len(session.model.conditioner.repair_calls), 1)
        self.assertEqual(
            session.model.conditioner.repair_calls[-1]["approved_completed_subtasks"],
            expected_memory,
        )

    def test_nonconsecutive_recurrence_commits_new_instance_and_fresh_queue(self):
        with transaction() as (session, tools):
            before = deepcopy(session._condition_summary())
            old_queue = [a.copy() for a in session.model.pending_actions]
            complete = complete_response(session)
            packet = act(tools, complete)
            self.assertEqual(packet["skill_route"]["stage"], "successor_review")
            self.assertEqual(
                session.model.conditioner.successor_calls[0]["completed_subtasks"],
                complete["completed"],
            )
            self.assertIn(PICK, before["approved_completed_subtasks"])
            self.assertEqual(session.owner, "gpt")
            self.assertEqual(len(session.model.pending_actions), 0)
            act(tools, handoff_response(session))
            self.assert_committed_fresh(
                session, before, PICK, complete["completed"], old_queue
            )

    def test_same_current_event_requires_real_provider_boolean_permission(self):
        for flag in (None, False, 1, "true", np.bool_(True)):
            with (
                self.subTest(permission=flag),
                transaction(
                    PRESS,
                    (PRESS,),
                    PRESS,
                    {} if flag is None else {"same_text_event_allowed": flag},
                ) as (session, tools),
            ):
                act(tools, complete_response(session))
                self.assert_rejected_unchanged(
                    session, tools, handoff_response(session)
                )
        with transaction(PRESS, (PRESS,), PRESS, {"same_text_event_allowed": True}) as (
            session,
            tools,
        ):
            before = deepcopy(session._condition_summary())
            old_queue = [a.copy() for a in session.model.pending_actions]
            act(tools, complete_response(session))
            self.assertEqual(
                session.awaiting_successor["proposal"]["same_text_event_allowed"], True
            )
            act(tools, handoff_response(session))
            self.assert_committed_fresh(
                session, before, PRESS, [PRESS, PRESS], old_queue
            )

    def test_invalid_provider_binding_and_memory_reject_without_moving_or_committing(
        self,
    ):
        with transaction(past=(PICK, PRESS, PICK)) as (session, tools):
            act(tools, complete_response(session))
            proposal = session.awaiting_successor["proposal"]
            index = session._condition_summary()["committed_idx"]
            memory = list(proposal["completed_input"])
            cases = [
                ("from_committed_idx", index - 1),
                ("from_committed_idx", True),
                ("to_committed_idx", index),
                ("to_committed_idx", index + 2),
                ("to_committed_idx", True),
                ("from_subtask", PICK),
                ("completed_input", memory[:-1]),
                ("completed_input", list(dict.fromkeys(memory))),
                ("completed_input", memory[::-1]),
                ("memory_update", None),
                ("memory_update", PICK),
                ("memory_version", session.memory_version - 1),
                ("memory_version", True),
                ("memory_version", str(session.memory_version)),
            ]
            for field, value in cases:
                with self.subTest(field=field, value=value):
                    original = deepcopy(proposal[field])
                    proposal[field] = value
                    self.assert_rejected_unchanged(
                        session, tools, handoff_response(session)
                    )
                    proposal[field] = original
            for field, value in [("completed", memory[:-1]), ("at_step", -1)]:
                with self.subTest(pending=field):
                    original = deepcopy(session.awaiting_successor[field])
                    session.awaiting_successor[field] = value
                    self.assert_rejected_unchanged(
                        session, tools, handoff_response(session)
                    )
                    session.awaiting_successor[field] = original

    def test_requery_stales_old_proposal_and_request_without_repeating_completion(self):
        with transaction() as (session, tools):
            act(tools, complete_response(session))
            old = handoff_response(session)
            memory = deepcopy(session.awaiting_successor["completed"])
            session.model.conditioner.successor_text = PRESS
            act(
                tools,
                dict(
                    mode="retry_successor",
                    request_id=session.request_id,
                    reason="Requery this completed stage without moving",
                    evidence=evidence(session),
                ),
            )
            self.assertNotEqual(
                old["proposal_id"],
                session.awaiting_successor["proposal"]["proposal_id"],
            )
            self.assert_rejected_unchanged(
                session,
                tools,
                dict(handoff_response(session), proposal_id=old["proposal_id"]),
            )
            self.assert_rejected_unchanged(
                session,
                tools,
                dict(handoff_response(session), request_id=old["request_id"]),
            )
            self.assertEqual(len(session.model.conditioner.memory_calls), 1)
            self.assertEqual(len(session.model.conditioner.successor_calls), 2)
            self.assertEqual(session.awaiting_successor["completed"], memory)
            act(tools, handoff_response(session))
            self.assertEqual(
                session._condition_summary()["approved_completed_subtasks"], memory
            )
            self.assertEqual(session._condition_summary()["current_subtask"], PRESS)

    def test_duplicate_memory_is_preserved_once_and_replays_cannot_append_again(self):
        past = [PRESS, PICK, PRESS]
        with transaction(PLACE, past, PRESS) as (session, tools):
            completion = complete_response(session)
            for invalid in (past, list(dict.fromkeys(completion["completed"]))):
                self.assert_rejected_unchanged(
                    session, tools, dict(completion, completed=invalid)
                )
            stale = deepcopy(completion)
            stale["evidence"]["instance_id"] = "obsolete-instance"
            self.assert_rejected_unchanged(session, tools, stale)
            act(tools, completion)
            self.assert_rejected_unchanged(session, tools, completion)
            approval = handoff_response(session)
            act(tools, approval)
            self.assertEqual(
                session._condition_summary()["approved_completed_subtasks"],
                past + [PLACE],
            )
            self.assertEqual(
                session._condition_summary()["approved_completed_subtasks"].count(
                    PRESS
                ),
                2,
            )
            self.assert_rejected_unchanged(session, tools, approval)
            self.assertEqual(len(session.model.conditioner.memory_calls), 1)
            self.assertEqual(len(session.completion_events), 1)

    def test_terminal_invalid_and_paraphrased_successors_never_commit(self):
        with transaction() as (session, tools):
            act(tools, complete_response(session))
            proposal = session.awaiting_successor["proposal"]
            for candidate in (
                "task_completed",
                " task complete ",
                "Task Completed",
                "",
                None,
            ):
                with self.subTest(candidate=candidate):
                    original = proposal["candidate_subtask"]
                    proposal["candidate_subtask"] = candidate
                    self.assert_rejected_unchanged(
                        session, tools, handoff_response(session)
                    )
                    proposal["candidate_subtask"] = original
            proposal["parse_valid"] = False
            self.assert_rejected_unchanged(session, tools, handoff_response(session))
            proposal["parse_valid"] = True
            before = snapshot(session)
            with self.assertRaisesRegex(ValueError, "exactly equal"):
                session.handoff(
                    request_id=session.request_id,
                    reason="Require the canonical provider text",
                    evidence=evidence(session),
                    proposal_id=proposal["proposal_id"],
                    next_text=PICK.upper(),
                )
            self.assertEqual(snapshot(session), before)

    def test_zero_motion_query_precedes_return_but_handoff_keeps_exact_joint_requirement(
        self,
    ):
        with transaction() as (session, tools):
            session._initial_joint_return_status = dict(verified=False)
            before = snapshot(session)
            act(tools, complete_response(session))
            self.assertEqual(len(session.model.conditioner.successor_calls), 1)
            self.assertEqual(snapshot(session)["acks"], before["acks"])
            self.assertEqual(snapshot(session)["measured"], before["measured"])
            self.assert_rejected_unchanged(session, tools, handoff_response(session))
            self.assertIsNotNone(session.awaiting_successor)

    def test_normalized_memory_acknowledgement_preserves_exact_approved_text(self):
        with transaction(
            metadata={"memory_update": "  PLACE   THE BLOCKS INTO THE BASKET.  "}
        ) as (session, tools):
            completed = complete_response(session)
            act(tools, completed)
            act(tools, handoff_response(session))
            self.assertEqual(
                session._condition_summary()["approved_completed_subtasks"][-1], PLACE
            )
            self.assertEqual(session._condition_summary()["current_subtask"], PICK)


if __name__ == "__main__":
    unittest.main()
