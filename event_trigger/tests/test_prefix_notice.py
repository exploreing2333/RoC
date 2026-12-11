from copy import deepcopy
from types import SimpleNamespace

import pytest

from event_trigger.engine.prefix_events import hold, deliver


def session():
    goal = dict(committed_idx=0, instance_id="s0", current_subtask="Press")
    actions = [[float(i)] * 14 for i in range(32)]
    return SimpleNamespace(
        request_id="r",
        owner="system0",
        owner_epoch=1,
        semantic_version=2,
        _chunk_serial=3,
        task=SimpleNamespace(take_action_cnt=11),
        model=SimpleNamespace(pending_actions=deepcopy(actions[11:])),
        _condition_summary=lambda: goal,
        _press_cycles=lambda: {},
        _pending_transition=lambda: dict(proposal_id="t"),
        _is_terminal_candidate=lambda x: x == "done",
        current_event=dict(type="INITIAL_REVIEW"),
        packet=dict(
            system0_proposal=dict(owner_epoch=1, semantic_version=2, proposal_id="p")
        ),
        _active_action_review=dict(
            proposal_id="p",
            request_id="r",
            source_chunk_serial=3,
            start_step=0,
            requested_steps=32,
            executed_steps=11,
            approved_goal=deepcopy(goal),
            actions_qpos=actions,
        ),
        _mixed_response=dict(
            proposal_id="p",
            request_id="r",
            mode="approve",
            steps=32,
            assessment=dict(intent_status="aligned"),
            press_arms=["left"],
        ),
    )


def submission():
    return dict(
        type="SUBTASK_SUBMISSION_REVIEW",
        layer="SUBTASK",
        blocking=True,
        evidence=dict(candidate_subtask="Swap", proposal_id="t"),
    )


def decline():
    return dict(
        type="PROGRESS_DECLINE_REVIEW",
        layer="SUBTASK",
        blocking=True,
        evidence=dict(recheck_reason="first"),
    )


def test_early_notification_delivered_before_new_commands():
    s = session()
    assert hold(s, submission()) is None
    assert deliver(s, None) is None
    s.task.take_action_cnt = 32
    s._active_action_review = None
    result = deliver(s, None)
    assert result["type"] == submission()["type"]
    assert result["prefix_notice_delivery"]["first_seen_step"] == 11
    assert result["prefix_notice_delivery"]["delivered_step"] == 32
    assert deliver(s, None) is None


def test_first_decline_surfaces_with_next_independent_event():
    s = session()
    s._mixed_response["press_low_decision"] = "policy_continue"
    assert hold(s, decline()) is None
    result = deliver(s, submission())
    assert result["type"] == submission()["type"]
    assert result["additional_events"][0]["type"] == decline()["type"]
    assert deliver(s, None) is None


@pytest.mark.parametrize(
    "change",
    (
        "command",
        "new_chunk",
        "changed_stage",
        "terminal",
        "retracted",
        "request",
        "recovery",
        "new_goal",
        "no_prefix",
        "contact",
    ),
)
def test_unrelated_cues_never_borrow_approval(change):
    s, e = session(), submission()
    if change == "command":
        s.model.pending_actions[0][0] += 1
    elif change == "new_chunk":
        s._chunk_serial += 1
    elif change == "changed_stage":
        s.semantic_version += 1
    elif change == "terminal":
        e["evidence"]["candidate_subtask"] = "done"
    elif change == "retracted":
        s._press_cycles = lambda: {"left": dict(low=4, end=8)}
    elif change == "request":
        s.request_id = "new"
    elif change == "recovery":
        s.owner = "gpt"
    elif change == "new_goal":
        s._active_action_review["approved_goal"]["instance_id"] = "old"
    elif change == "no_prefix":
        s._active_action_review = None
    elif change == "contact":
        e["type"] = "PRESS_LOW_POINT_REVIEW"
    assert hold(s, e) is e


def test_first_and_worsening_decline_are_distinct():
    s, e = session(), decline()
    assert hold(s, e) is e
    s._mixed_response["press_low_decision"] = "policy_continue"
    e["evidence"]["recheck_reason"] = "worsened"
    assert hold(s, e) is e


def test_changed_candidate_stops_before_dispatch_and_stale_notice_does_not_reappear():
    s = session()
    assert hold(s, submission()) is None
    s.model.pending_actions[0][0] += 1
    assert deliver(s, None)["type"] == submission()["type"]
    assert deliver(s, None) is None
    s = session()
    assert hold(s, submission()) is None
    s._pending_transition = lambda: dict(proposal_id="replacement")
    assert deliver(s, decline()) == decline()
    assert deliver(s, None) is None
