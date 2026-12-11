"""Real semantic transactions with synthetic providers, robot, and observations."""

from contextlib import contextmanager
from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

from event_trigger.engine.successor_transactions import System05SuccessorDirectSession

if __package__:
    from .support import evidence
    from .test_successor_recurrence import (
        transaction,
        complete_response,
        snapshot,
        PICK,
        PLACE,
        PRESS,
    )
else:
    from support import evidence
    from test_successor_recurrence import (
        transaction,
        complete_response,
        snapshot,
        PICK,
        PLACE,
        PRESS,
    )


def proposal_for(session, candidate=PICK, **extra):
    active = session._condition_summary()
    proposal = dict(
        schema="monitor.transition_candidate.v1",
        proposal_id="monitor-f000000-i003-to004",
        from_committed_idx=active["committed_idx"],
        to_committed_idx=active["committed_idx"] + 1,
        from_subtask=active["current_subtask"],
        candidate_subtask=candidate,
        memory_update=active["current_subtask"],
        generated_text="Original provider completion",
    )
    proposal.update(extra)
    return proposal


def publish_candidate(session, proposal):
    session.model.conditioner.pending_transition = deepcopy(proposal)
    session._next_event = dict(
        type="SUBTASK_SUBMISSION_REVIEW",
        layer="SUBTASK",
        blocking=True,
        evidence=deepcopy(proposal),
    )
    return session.publish("Review the actual pending System05 candidate")


@contextmanager
def candidate_session(*, owner="gpt", candidate=PICK, current=PLACE, metadata=None):
    with transaction(current=current, past=(PRESS, PICK, PRESS)) as (session, _):
        if owner == "system0":
            session.owner, session.takeover = "system0", None
        publish_candidate(session, proposal_for(session, candidate, **(metadata or {})))
        yield session


def acceptance(session, *, terminal=False):
    response = complete_response(session)
    response.pop("mode")
    response["proposal_id"] = (
        (session.awaiting_successor or {}).get("proposal")
        or session.packet["pending_transition"]
    )["proposal_id"]
    if terminal:
        response["evidence"]["entire_task_complete"] = True
        response["evidence"]["requirements"] = [
            dict(
                description="Every requirement of the full instruction is visibly complete; both arms are clear",
                satisfied=True,
            )
        ]
    return response


def complete_snapshot(session):
    return dict(
        transaction=snapshot(session),
        pending=deepcopy(session._pending_transition()),
        packet=deepcopy(session.packet),
        acceptances=deepcopy(session.transition_acceptances),
        terminal=deepcopy(session.task_completion_review),
        hooks=list(session.model._progress_futures),
    )


class SemanticCandidateReuseTests(unittest.TestCase):
    def test_empty_queue_semantic_review_publishes_exact_current_stage_candidate(self):
        from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
        from event_trigger.policy_agent.robodojo.io import ControllerContractError
        from support import composition, assessment

        with candidate_session(owner="system0") as session:
            model = session.model
            count = len(model.pending_actions)
            for _ in range(count):
                session._execute_system0_policy_step(session._raw_observation())
            self.assertFalse(model.pending_actions)
            before = (
                session.task.take_action_cnt,
                deepcopy(session._condition_summary()),
                deepcopy(session._pending_transition()),
            )
            inference = model.inference_count
            packet = session.publish("Queue boundary semantic review")
            self.assertEqual(model.inference_count, inference + 1)
            self.assertEqual(
                (
                    session.task.take_action_cnt,
                    session._condition_summary(),
                    session._pending_transition(),
                ),
                before,
            )
            self.assertEqual(
                model.generated_conditions[-1].current_subtask,
                before[1]["current_subtask"],
            )
            packet["observation_path"] = str(
                session.output / "observations/queue_boundary.json"
            )
            ticket = DecisionTicket(
                packet, composition().tool_specs(hybrid_direct=True)
            )
            decision = dict(
                mode="approve",
                reason="Synthetic aligned candidate",
                steps=1,
                assessment=dict(assessment(), execution_status="progressing"),
                press_arms=[],
            )
            self.assertEqual(
                ticket.bind(decision, packet)["proposal_id"],
                packet["system0_proposal"]["proposal_id"],
            )
            broken = deepcopy(packet)
            broken.pop("system0_proposal")
            with self.assertRaisesRegex(
                ControllerContractError, "exact current System0 candidate"
            ):
                DecisionTicket(
                    broken, composition().tool_specs(hybrid_direct=True)
                ).bind(decision, broken)

    def test_terminal_approval_finishes_on_cached_stride2_observation(self):
        with candidate_session(owner="system0", candidate="task_completed") as session:
            model = session.model
            session.task.step_lim = 1000
            session.task.take_action_cnt = model.step_count = 409
            model.progress_stride = 2
            model.observations = [None] * 409
            session._last_ingested_identity = (408, 408)
            session._system0_preview_prepared_for = None
            session._discarded_prepared_observation = False
            model.sync_progress_source_history = lambda: self.assertEqual(
                len(model.observations) - 1, model.step_count
            )
            publish_candidate(session, proposal_for(session, "task_completed"))
            before_queries = len(model.progress_submissions)
            reply = session.verify_completion(**acceptance(session, terminal=True))
            self.assertTrue(session.finished)
            self.assertIsNone(reply["packet"])
            self.assertEqual(session.task.take_action_cnt, 409)
            self.assertEqual(model.step_count, 409)
            self.assertEqual(len(model.observations), 410)
            self.assertEqual(len(model.progress_submissions), before_queries)
            self.assertEqual(model.conditioner.successor_calls, [])

    def test_valid_pending_reuses_canonical_text_with_zero_language_for_both_owners(
        self,
    ):
        for owner in ("system0", "gpt"):
            with self.subTest(owner=owner), candidate_session(owner=owner) as session:
                before = deepcopy(session._condition_summary())
                original = deepcopy(session.packet["pending_transition"])
                provider = session.model.conditioner
                response = acceptance(session)
                commit = provider.repair_semantic_state
                seen = []

                def repair(**kwargs):
                    seen.append(deepcopy(provider.pending_transition))
                    return commit(**kwargs)

                provider.repair_semantic_state = repair
                hook = Mock()
                session._before_completion_commit = hook
                result = session.accept_transition(**response)
                after = session._condition_summary()
                self.assertEqual(after["current_subtask"], PICK)
                self.assertEqual(after["committed_idx"], before["committed_idx"] + 1)
                self.assertEqual(
                    after["approved_completed_subtasks"], [PRESS, PICK, PRESS, PLACE]
                )
                self.assertEqual(seen, [original])
                self.assertEqual(provider.successor_calls, [])
                self.assertEqual(provider.memory_calls, [])
                self.assertEqual(provider.repair_calls[0]["memory_version"], 1)
                self.assertEqual(session.memory_version, 1)
                self.assertEqual(session.owner, "system0")
                self.assertIsNone(session.awaiting_successor)
                self.assertIsNone(provider.pending_transition)
                self.assertEqual(session.task.take_action_cnt, 0)
                self.assertEqual(session.model.inference_count, 2)
                self.assertEqual(
                    session.model.generated_conditions[-1].current_subtask, PICK
                )
                hook.assert_called_once_with()
                record = session.transition_acceptances[-1]
                self.assertEqual(record["status"], "committed")
                self.assertEqual(
                    record["source"], "system05_pending_transition_acceptance"
                )
                self.assertEqual(
                    session.history[0]["response"]["decision"], "accept_transition"
                )
                self.assertEqual(
                    result["packet"]["system05"]["current_subtask_source"],
                    record["source"],
                )
                self.assertEqual(session.successor_corrections, [])
                before_replay = complete_snapshot(session)
                with self.assertRaises(ValueError):
                    session.accept_transition(**response)
                self.assertEqual(complete_snapshot(session), before_replay)

    def test_side_effect_free_preflight_and_detached_proposal(self):
        with candidate_session() as session:
            before = complete_snapshot(session)
            checked = session._validate_candidate_acceptance(**acceptance(session))
            self.assertEqual(complete_snapshot(session), before)
            checked[1]["candidate_subtask"] = "Changed returned copy"
            checked[2]["approved_completed_subtasks"].append("Changed returned copy")
            self.assertEqual(complete_snapshot(session), before)

    def test_stale_request_candidate_identity_and_failed_evidence_do_not_mutate(self):
        with candidate_session() as session:
            valid = acceptance(session)
            invalid = [
                dict(request_id="stale"),
                dict(proposal_id="stale"),
                dict(reason=""),
                dict(completed=list(dict.fromkeys(valid["completed"]))),
                dict(completed=valid["completed"][::-1]),
            ]
            invalid += [
                dict(evidence=dict(valid["evidence"], **change))
                for change in (
                    dict(entire_subtask_complete=False),
                    dict(instance_id="stale"),
                    dict(requirements=[]),
                    dict(
                        requirements=[dict(description="Unfinished", satisfied=False)]
                    ),
                    dict(observation_paths=[]),
                    dict(reason=""),
                )
            ]
            hook = session._before_completion_commit = Mock()
            for change in invalid:
                with self.subTest(change=change):
                    before = complete_snapshot(session)
                    with self.assertRaises(ValueError):
                        session.accept_transition(**dict(valid, **change))
                    self.assertEqual(complete_snapshot(session), before)
            hook.assert_not_called()

    def test_invalid_provider_fields_and_same_id_replacement_never_commit(self):
        changes = [
            dict(from_committed_idx=True),
            dict(to_committed_idx=20),
            dict(from_subtask=PICK),
            dict(memory_update=PRESS),
            dict(parse_valid=False),
            dict(parse_valid=1),
            dict(parse_error="invalid payload"),
            dict(candidate_subtask=""),
            dict(candidate_subtask="task_completed"),
            dict(memory_version=True),
            dict(memory_version=20),
            dict(completed_input=[PRESS]),
        ]
        for change in changes:
            with (
                self.subTest(change=change),
                candidate_session(metadata=change) as session,
            ):
                before = complete_snapshot(session)
                with self.assertRaises(ValueError):
                    session.accept_transition(**acceptance(session))
                self.assertEqual(complete_snapshot(session), before)
        with candidate_session() as session:
            session.model.conditioner.pending_transition["generated_text"] = (
                "Replaced under the same id"
            )
            before = complete_snapshot(session)
            with self.assertRaisesRegex(ValueError, "exactly equal"):
                session.accept_transition(**acceptance(session))
            self.assertEqual(complete_snapshot(session), before)

    def test_repeated_text_requires_explicit_boolean_permission_and_preserves_repeats(
        self,
    ):
        for flag in (None, False, 1, "true"):
            with (
                self.subTest(flag=flag),
                candidate_session(
                    candidate=PRESS,
                    current=PRESS,
                    metadata={"same_text_event_allowed": flag},
                ) as session,
            ):
                before = complete_snapshot(session)
                with self.assertRaisesRegex(ValueError, "Same-text"):
                    session.accept_transition(**acceptance(session))
                self.assertEqual(complete_snapshot(session), before)
        with candidate_session(
            candidate=PRESS, current=PRESS, metadata={"same_text_event_allowed": True}
        ) as session:
            index = session._condition_summary()["committed_idx"]
            session.accept_transition(**acceptance(session))
            self.assertEqual(session._condition_summary()["committed_idx"], index + 1)
            self.assertEqual(
                session._condition_summary()["approved_completed_subtasks"],
                [PRESS, PICK, PRESS, PRESS],
            )

    def test_exact_joint_return_required_for_direct_acceptance(self):
        with candidate_session() as session:
            session._initial_joint_return_status = dict(verified=False)
            before = complete_snapshot(session)
            with self.assertRaisesRegex(ValueError, "initial-joint"):
                session.accept_transition(**acceptance(session))
            self.assertEqual(complete_snapshot(session), before)
            session._initial_joint_return_status = dict(verified=True)
            session.task.ownrobot.state[0] += 0.01
            before = complete_snapshot(session)
            with self.assertRaisesRegex(ValueError, "initial-joint"):
                session.accept_transition(**acceptance(session))
            self.assertEqual(complete_snapshot(session), before)

    def test_drain_revalidates_before_commit_hook_or_transaction_changes(self):
        for change in ("proposal", "active", "memory"):
            with (
                self.subTest(change=change),
                candidate_session(owner="system0") as session,
            ):
                response = acceptance(session)
                provider = session.model.conditioner
                hook = session._before_completion_commit = Mock()
                before = snapshot(session)

                def drain():
                    if change == "proposal":
                        provider.pending_transition["candidate_subtask"] = PRESS
                    elif change == "active":
                        session.model._latest_progress_condition.current_subtask = PRESS
                    else:
                        session.model._latest_progress_condition.execution_history.append(
                            PLACE
                        )

                session.model._collect_completed_progress = drain
                with self.assertRaises(ValueError):
                    session.accept_transition(**response)
                hook.assert_not_called()
                after = snapshot(session)
                for key in (
                    "queue",
                    "owner",
                    "memory_version",
                    "provider",
                    "reviews",
                    "completions",
                    "resolved",
                    "acks",
                ):
                    self.assertEqual(after[key], before[key])

    def test_atomic_commit_failure_rolls_back_version_without_fabricating_awaiting_successor(
        self,
    ):
        with candidate_session() as session:
            original = deepcopy(session._condition_summary())
            provider = session.model.conditioner
            provider.repair_semantic_state = Mock(
                side_effect=RuntimeError("Provider refused atomic repair")
            )
            with self.assertRaisesRegex(RuntimeError, "atomic repair"):
                session.accept_transition(**acceptance(session))
            self.assertEqual(session._condition_summary(), original)
            self.assertEqual(session.memory_version, 0)
            self.assertIsNone(session.awaiting_successor)
            self.assertEqual(session.owner, "gpt")
            self.assertEqual(
                session.transition_acceptances[-1]["status"], "not_committed"
            )
            self.assertEqual(provider.successor_calls, [])
            self.assertEqual(session.completion_events, [])

    def test_post_commit_replan_failure_retains_committed_memory_version(self):
        with candidate_session() as session:
            session.model.fail_step = True
            with self.assertRaisesRegex(RuntimeError, "inference failure"):
                session.accept_transition(**acceptance(session))
            self.assertEqual(session.memory_version, 1)
            self.assertEqual(session._condition_summary()["current_subtask"], PICK)
            self.assertEqual(session.transition_acceptances[-1]["status"], "committed")
            self.assertIsNone(session.awaiting_successor)

    def test_candidate_binding_is_released_before_new_stage_progress(self):
        with candidate_session() as session:
            replan = session._replan_from_ingested_observation

            def fresh_replan(condition):
                self.assertIsNone(session._accepting_transition)
                self.assertIsNone(session._pending_transition())
                session._sync_semantic_source_history()
                return replan(condition)

            session._replan_from_ingested_observation = fresh_replan
            session.accept_transition(**acceptance(session))
            self.assertEqual(session.transition_acceptances[-1]["status"], "committed")

    def test_unsuitable_pending_candidate_can_be_explicitly_rejected_and_requeried(
        self,
    ):
        for candidate in (PICK, "task_completed"):
            with (
                self.subTest(candidate=candidate),
                candidate_session(candidate=candidate) as session,
            ):
                response = complete_response(session)
                response.pop("mode")
                session.complete_subtask(**response)
                self.assertEqual(len(session.model.conditioner.successor_calls), 1)
                self.assertEqual(session.transition_acceptances, [])
                self.assertEqual(session._condition_summary()["current_subtask"], PLACE)
                self.assertEqual(
                    session.awaiting_successor["completed"], [PRESS, PICK, PRESS, PLACE]
                )


class TerminalCandidateTests(unittest.TestCase):
    def test_terminal_requires_whole_instruction_evidence_and_real_bound_sentinel(self):
        for candidate in (PICK, "task_completed"):
            with (
                self.subTest(candidate=candidate),
                candidate_session(candidate=candidate) as session,
            ):
                response = acceptance(session, terminal=True)
                if candidate == "task_completed":
                    response["evidence"].pop("entire_task_complete")
                before = complete_snapshot(session)
                with self.assertRaises(ValueError):
                    session.verify_completion(**response)
                self.assertEqual(complete_snapshot(session), before)

    def test_pending_terminal_keeps_final_goal_without_query_replan_or_fake_success(
        self,
    ):
        for owner in ("system0", "gpt"):
            with (
                self.subTest(owner=owner),
                candidate_session(owner=owner, candidate="Task_Completed") as session,
            ):
                before = deepcopy(session._condition_summary())
                inference = session.model.inference_count
                pending_count = len(session.model.pending_actions)
                response = acceptance(session, terminal=True)
                session._initial_joint_return_status = None
                reply = session.verify_completion(**response)
                self.assertIsNone(reply["packet"])
                self.assertFalse(reply["result"]["native_success"])
                self.assertTrue(reply["result"]["agent_approved_task_complete"])
                self.assertEqual(session.owner, owner)
                if owner == "gpt":
                    self.assertEqual(session.takeover["text"], PLACE)
                else:
                    self.assertIsNone(session.takeover)
                self.assertEqual(session._condition_summary(), before)
                self.assertFalse(session.task.eval_success)
                self.assertTrue(session.finished)
                self.assertEqual(session.model.inference_count, inference)
                self.assertEqual(session.model.conditioner.successor_calls, [])
                self.assertEqual(session.model.conditioner.repair_calls, [])
                self.assertEqual(session.model.conditioner.memory_calls, [])
                self.assertEqual(session.task.take_action_cnt, 0)
                self.assertEqual(
                    len(session.model.pending_actions),
                    pending_count if owner == "system0" else 0,
                )
                self.assertEqual(len(session.completion_events), 1)
                self.assertEqual(
                    session.task_completion_review["completed_subtasks"],
                    [PRESS, PICK, PRESS, PLACE],
                )
                with self.assertRaises(ValueError):
                    session.verify_completion(**response)
                self.assertEqual(len(session.completion_events), 1)

    def test_queried_terminal_retains_rejection_choices_and_reuses_completion_record(
        self,
    ):
        with transaction(successor="task_completed") as (session, _):
            response = complete_response(session)
            response.pop("mode")
            session.complete_subtask(**response)
            self.assertEqual(
                session._successor_decisions(),
                ["verify_completion", "retry_successor", "withdraw_completion", "stop"],
            )
            session.awaiting_successor["query_attempts"] = 3
            self.assertEqual(
                session._successor_decisions(),
                [
                    "verify_completion",
                    "correct_successor",
                    "withdraw_completion",
                    "stop",
                ],
            )
            session.awaiting_successor["query_attempts"] = 1
            version = session.memory_version
            session._last_ingested_identity = None
            session._discarded_prepared_observation = False
            with patch.object(
                session.model.conditioner,
                "propose_after_gpt_completion",
                side_effect=AssertionError("No terminal successor requery"),
            ):
                session.verify_completion(**acceptance(session, terminal=True))
            self.assertEqual(len(session.model.conditioner.successor_calls), 1)
            self.assertEqual(session.memory_version, version)
            self.assertIsNone(session.awaiting_successor)
            self.assertEqual(session._condition_summary()["current_subtask"], PLACE)
            self.assertEqual(
                session._condition_summary()["approved_completed_subtasks"],
                ["Prepare the workspace.", PICK],
            )
            self.assertEqual(
                session.completion_events[0]["completed_subtasks"],
                ["Prepare the workspace.", PICK, PLACE],
            )
            self.assertEqual(session.model.conditioner.repair_calls, [])

    def test_approved_completion_rejects_further_motion_and_queries(self):
        with candidate_session(candidate="task_completed") as session:
            response = acceptance(session, terminal=True)
            before = (session.task.take_action_cnt, session.model.inference_count)
            reply = session.verify_completion(**response)
            self.assertTrue(session.finished)
            self.assertIsNone(reply["packet"])
            with self.assertRaises(ValueError):
                session.verify_completion(**response)
            self.assertEqual(
                (session.task.take_action_cnt, session.model.inference_count), before
            )
            self.assertEqual(session.model.conditioner.successor_calls, [])
            self.assertEqual(len(session.completion_events), 1)

    def test_terminal_approval_preserves_actual_native_success_truncation_or_failure(
        self,
    ):
        for outcome in ("success", "truncation", "stop"):
            with (
                self.subTest(outcome=outcome),
                candidate_session(candidate="task_completed") as session,
            ):
                if outcome == "success":
                    session.task.eval_success = True
                elif outcome == "truncation":
                    session.task.step_lim = session.task.take_action_cnt
                result = session.verify_completion(
                    **acceptance(session, terminal=True)
                )["result"]
                self.assertTrue(session.finished)
                self.assertEqual(result["native_success"], outcome == "success")
                self.assertEqual(result["terminated"], outcome == "success")
                self.assertEqual(result["truncated"], outcome == "truncation")
                self.assertEqual(result["early_stopped"], outcome == "stop")
                self.assertEqual(
                    result["terminal_verification_native_success"], outcome == "success"
                )
                self.assertTrue(result["agent_approved_task_complete"])
                self.assertFalse(result["awaiting_successor_approval"])
                self.assertEqual(len(session.completion_events), 1)
                json.dumps(result)
                persisted = json.loads((session.output / "result.json").read_text())
                self.assertEqual(persisted["native_success"], outcome == "success")

    def test_already_native_terminal_finishes_without_takeover_or_sentinel_commit(self):
        with candidate_session(owner="system0", candidate="task_completed") as session:
            session.task.eval_success = True
            response = acceptance(session, terminal=True)
            reply = session.verify_completion(**response)
            self.assertIsNone(reply["packet"])
            self.assertTrue(reply["result"]["native_success"])
            self.assertEqual(session.owner, "system0")
            self.assertIsNone(session.takeover)
            self.assertEqual(session.model.conditioner.successor_calls, [])
            self.assertEqual(session.model.conditioner.repair_calls, [])
            self.assertEqual(session._condition_summary()["current_subtask"], PLACE)


if __name__ == "__main__":
    unittest.main()
