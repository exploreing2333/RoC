"""Terminal inspection preserves held state; real handback keeps its gates."""

from copy import deepcopy
import pytest

from support import evidence, composition
from test_successor_recurrence import (
    transaction,
    complete_response,
    act,
    snapshot,
    PICK,
    PRESS,
)
from test_combined_semantic_review import decide


def unreturned(s, tools, *, closed=True):
    s._initial_joint_return_status = None
    if closed:
        s.task.ownrobot.state[6] = 0.0
    s.native.last_obs = s.native.observation()
    s._next_event = dict(
        type="GPT_DIRECT_REVIEW", layer="ACTION", blocking=True, evidence={}
    )
    tools._packet(
        dict(result=None, packet=s.publish("Held goal, no initial-joint return"))
    )


def facts(s):
    active = s._condition_summary()
    return dict(
        entire_subtask_complete=True,
        completed=active["approved_completed_subtasks"] + [active["current_subtask"]],
        requirements=[
            dict(
                description="The required target remains held and the intended lift is complete",
                satisfied=True,
            )
        ],
    )


def direct_response(s):
    return dict(
        mode="eef",
        request_id=s.request_id,
        reason="Continue the unfinished lift",
        steps=1,
        target={
            a: dict(
                position=list(p["position"]),
                quaternion_wxyz=list(p["quaternion_wxyz"]),
                gripper_closed=s._grippers()[i] < 0.5,
            )
            for i, (a, p) in enumerate(s._eef_summary().items())
        },
    )


@pytest.mark.parametrize("pending", [False, True])
def test_held_terminal_can_finish_without_release_reset_or_policy_motion(pending):
    with transaction(current=PICK, successor="task_completed") as (s, tools):
        unreturned(s, tools)
        before = (
            s.task.take_action_cnt,
            s.task.scene.physics_steps,
            s.model.inference_count,
        )
        grips = list(s._grippers())
        if pending:
            active = s._condition_summary()
            s.model.conditioner.pending_transition = dict(
                schema="monitor.transition_candidate.v1",
                proposal_id="held-terminal",
                from_committed_idx=active["committed_idx"],
                to_committed_idx=active["committed_idx"] + 1,
                from_subtask=active["current_subtask"],
                candidate_subtask="task_completed",
                memory_update=active["current_subtask"],
                completed_input=facts(s)["completed"],
                memory_version=s.memory_version,
            )
            tools._packet(
                dict(result=None, packet=s.publish("Terminal candidate while holding"))
            )
        else:
            decide(
                tools,
                mode="complete_subtask",
                reason="Inspect the actual successor without undoing the goal",
                **facts(s),
            )
        assert "verify_completion" in tools.request["allowed_decisions"]
        decide(
            tools,
            mode="verify_completion",
            reason="The final relation still holds now",
            entire_task_complete=True,
            **facts(s),
        )
        assert s.finished and tools.result["native_success"] is False
        assert before == (
            s.task.take_action_cnt,
            s.task.scene.physics_steps,
            s.model.inference_count,
        )
        assert list(s._grippers()) == grips
        assert len(s.model.conditioner.successor_calls) == (0 if pending else 1)


def test_actionable_successor_cannot_bypass_initial_return():
    with transaction(current=PICK, successor=PRESS) as (s, tools):
        unreturned(s, tools)
        act(tools, complete_response(s))
        assert "handoff" not in tools.request["allowed_decisions"]
        assert {"eef", "return_initial_joints"} <= set(
            tools.request["allowed_decisions"]
        )
        before = snapshot(s)
        with pytest.raises(ValueError, match="episode-start arm joint"):
            s.handoff(
                request_id=s.request_id,
                reason="Premature physical handback",
                evidence=evidence(s),
                proposal_id=s.awaiting_successor["proposal"]["proposal_id"],
            )
        assert snapshot(s) == before


def test_direct_motion_withdraws_query_without_committing_or_replaying_it():
    with transaction(current=PICK, successor=PRESS) as (s, tools):
        unreturned(s, tools)
        original = deepcopy(s._condition_summary())
        act(tools, complete_response(s))
        old_id = s.awaiting_successor["proposal"]["proposal_id"]
        before = s.task.take_action_cnt
        response = direct_response(s)
        act(tools, response)
        assert s.task.take_action_cnt == before + 1
        assert s.awaiting_successor is None and s._pending_transition() is None
        assert s._condition_summary() == original
        assert s.owner == "gpt" and s._initial_joint_return_status is None
        assert len(s.model.conditioner.successor_calls) == 1
        assert (
            s.history[-1]["response"]["withdrawn_completion_query"]["proposal_id"]
            == old_id
        )
        with pytest.raises(ValueError):
            s.handoff(
                request_id=s.request_id,
                reason="Stale proposal",
                evidence=evidence(s),
                proposal_id=old_id,
            )


def test_invalid_motion_does_not_withdraw_query_or_move():
    with transaction(current=PICK, successor=PRESS) as (s, tools):
        unreturned(s, tools)
        act(tools, complete_response(s))
        before = snapshot(s)
        response = direct_response(s)
        response["target"]["left"]["position"][0] += 10
        with pytest.raises(composition().InputError):
            act(tools, response)
        assert snapshot(s) == before


def test_return_withdraws_query_and_requires_a_fresh_successor():
    with transaction(current=PICK, successor=PRESS) as (s, tools):
        unreturned(s, tools, closed=False)
        act(tools, complete_response(s))
        old_id = s.awaiting_successor["proposal"]["proposal_id"]
        decide(
            tools,
            mode="return_initial_joints",
            reason="Goal is released and physical handback is appropriate",
            entire_subtask_complete=True,
            requirements=[
                dict(description="Goal complete, hands open and clear", satisfied=True)
            ],
        )
        assert s.awaiting_successor is None
        assert s._initial_joint_return_status["verified"] is True
        assert len(s.model.conditioner.successor_calls) == 1
        act(tools, complete_response(s))
        assert s.awaiting_successor["proposal"]["proposal_id"] != old_id
        assert "handoff" in tools.request["allowed_decisions"]
