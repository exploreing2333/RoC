"""A prior accepted occurrence permits a bounded numeric notice, never another press."""

from types import SimpleNamespace

import pytest

from event_trigger.engine.press_routine import deliver_repeat_decline


def session():
    state = dict(instance_id="s3_idx3", committed_idx=3, current_subtask="Press middle")
    profile = dict(
        arms=("left",),
        goal=(3, "Press middle"),
        repeat_press_binding=("s3_idx3", 3, 3, 3),
    )
    return SimpleNamespace(
        task=SimpleNamespace(take_action_cnt=205, step_lim=500),
        owner="system0",
        owner_epoch=3,
        semantic_version=3,
        memory_version=3,
        _condition_summary=lambda: state,
        _press_profile=profile,
        _press_arms=lambda: {"left"},
        _mixed_grasp_scope=lambda: None,
        _pending_transition=lambda: None,
        awaiting_successor=None,
        task_completion_review=None,
        _observation_due_step=None,
        _active_action_review=None,
        system0_review_prefix=32,
        press_routine_config=dict(enabled=True),
    )


def decline(reason="first"):
    return dict(
        type="PROGRESS_DECLINE_REVIEW",
        layer="SUBTASK",
        blocking=True,
        evidence=dict(source_obs_id=204, recheck_reason=reason),
        combined_trigger_reasons=["PROGRESS_DECLINE_REVIEW"],
    )


def test_repeat_dip_is_delivered_once_with_the_next_low():
    s = session()
    assert deliver_repeat_decline(s, decline()) is None
    s.task.take_action_cnt += 6
    assert deliver_repeat_decline(s, None) is None
    event = dict(type="PRESS_LOW_POINT_REVIEW", layer="ACTION", blocking=True)
    reply = deliver_repeat_decline(s, event)
    (notice,) = reply["additional_events"]
    assert reply["type"] == event["type"] and "additional_events" not in event
    assert (notice["first_seen_step"], notice["delivered_step"]) == (205, 211)
    assert notice["evidence"]["source_obs_id"] == 204
    assert deliver_repeat_decline(s, None) is None


@pytest.mark.parametrize(
    "interruption",
    [
        "different_target",
        "explicit_endpoint",
        "worsened",
        "deadline",
        "grasp",
        "scope_change",
    ],
)
def test_held_dip_respects_intervening_events_and_identity(interruption):
    s = session()
    assert deliver_repeat_decline(s, decline()) is None
    s.task.take_action_cnt += 1
    event = None
    if interruption == "different_target":
        s._pending_transition = lambda: dict(candidate_subtask="Press confirm")
    elif interruption == "explicit_endpoint":
        s._observation_due_step = s.task.take_action_cnt
    elif interruption == "worsened":
        event = decline(reason="worsened")
    elif interruption == "deadline":
        s.task.take_action_cnt = 237
    elif interruption == "grasp":
        event = dict(type="INTERACTION_MIX_REVIEW", layer="ACTION", blocking=True)
    else:
        s.owner_epoch += 1
    result = deliver_repeat_decline(s, event)
    if interruption == "scope_change":
        assert result is None
    elif event:
        assert (
            result["type"] == event["type"]
            and result["additional_events"][0]["first_seen_step"] == 205
        )
    else:
        assert (
            result["type"] == "PROGRESS_DECLINE_REVIEW"
            and result["delivered_step"] == s.task.take_action_cnt
        )
    assert "repeat_decline_notice" not in s._press_profile


@pytest.mark.parametrize(
    "reason",
    [
        "new_target",
        "changed_successor",
        "ongoing_prefix",
        "combined_event",
        "worsened",
        "manual",
        "end_of_episode",
    ],
)
def test_standalone_reviews_preserved(reason):
    s = session()
    event = decline()
    if reason == "new_target":
        del s._press_profile["repeat_press_binding"]
    elif reason == "changed_successor":
        s._pending_transition = lambda: dict(candidate_subtask="Press confirm")
    elif reason == "ongoing_prefix":
        s._active_action_review = dict(executed_steps=2, requested_steps=5)
    elif reason == "combined_event":
        event["additional_events"] = [dict(type="SUBTASK_SUBMISSION_REVIEW")]
    elif reason == "worsened":
        event = decline("worsened")
    elif reason == "manual":
        s._press_profile["routine_manual"] = True
    else:
        s.task.step_lim = 206
    assert deliver_repeat_decline(s, event) is event
    assert "repeat_decline_notice" not in s._press_profile
