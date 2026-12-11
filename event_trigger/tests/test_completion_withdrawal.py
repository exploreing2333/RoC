"""Retracting a completion claim cannot append an unsuccessful occurrence."""

from copy import deepcopy
import pytest
from support import composition, evidence
from test_successor_recurrence import (
    transaction,
    act,
    complete_response,
    handoff_response,
)
from test_successor_correction import choose


@pytest.mark.parametrize("owner", ["system0", "gpt"])
def test_withdrawal_retains_goal_memory_owner_and_executed_interactions(owner):
    with transaction() as (session, tools):
        if owner == "system0":
            session.owner, session.takeover = owner, None
            tools._packet(
                dict(result=None, packet=session.publish("Current stage reviewed"))
            )
        active = deepcopy(session._condition_summary())
        locked = deepcopy(session.takeover)
        session._acquired_grasp_arms = {"left"}
        act(tools, complete_response(session))
        stale = handoff_response(session)
        queries = len(session.model.conditioner.successor_calls)
        choose(
            tools,
            mode="withdraw_completion",
            reason="The required final relation is still absent",
            requirements=[
                dict(description="Establish the final relation", satisfied=False)
            ],
        )
        assert session._condition_summary() == active
        assert session.owner == owner and session.takeover == locked
        assert session.awaiting_successor is None
        assert session._pending_transition() is None
        assert session._acquired_grasp_arms == {"left"}
        assert session.task.take_action_cnt == 0
        assert len(session.model.conditioner.successor_calls) == queries
        assert (
            session.completion_withdrawals[-1]["completed"]
            == active["approved_completed_subtasks"]
        )
        assert session.completion_withdrawals[-1]["executed_steps"] == 0
        assert "withdraw_completion" not in tools.request["allowed_decisions"]
        with pytest.raises(composition().InputError):
            act(tools, stale)


def test_retracted_completion_cannot_requery_or_commit_cached_success_evidence():
    for mode in ("retry_successor", "handoff"):
        with transaction() as (session, tools):
            act(tools, complete_response(session))
            before = deepcopy(session._condition_summary())
            pending = deepcopy(session.awaiting_successor)
            response = handoff_response(session)
            response.update(
                mode=mode,
                evidence=evidence(
                    session,
                    entire_subtask_complete=False,
                    requirements=[
                        dict(description="The goal remains incomplete", satisfied=False)
                    ],
                ),
            )
            if mode == "retry_successor":
                response.pop("proposal_id", None)
                response.pop("press_arms", None)
            with pytest.raises(composition().InputError):
                act(tools, response)
            assert session._condition_summary() == before
            assert session.awaiting_successor == pending
            assert session.task.take_action_cnt == 0


def test_withdrawal_requires_actual_unmet_requirement_and_current_ticket():
    with transaction() as (session, tools):
        act(tools, complete_response(session))
        for requirements in (
            [],
            [dict(description="Already complete", satisfied=True)],
        ):
            with pytest.raises(composition().InputError):
                choose(
                    tools,
                    mode="withdraw_completion",
                    reason="Reconsider the goal",
                    requirements=requirements,
                )
        assert session.awaiting_successor is not None
        assert session.task.take_action_cnt == 0


def test_history_drain_cannot_change_the_bound_withdrawal():
    with transaction() as (session, tools):
        act(tools, complete_response(session))
        original = session._sync_semantic_source_history

        def change_pending():
            original()
            session.awaiting_successor["query_attempts"] += 1

        session._sync_semantic_source_history = change_pending
        with pytest.raises(composition().InputError):
            choose(
                tools,
                mode="withdraw_completion",
                reason="The current target relation is missing",
                requirements=[
                    dict(description="Finish the current goal", satisfied=False)
                ],
            )
        assert session.request_id not in session._resolved_request_ids
        assert session.task.take_action_cnt == 0
