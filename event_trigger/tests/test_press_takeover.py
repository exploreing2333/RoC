"""Local corrections never select exclusive recovery on the agent's behalf."""

from copy import deepcopy

import pytest

from support import session_double, mixed_response, condition, evidence
from event_trigger.engine.direct_escalation import REPEATED


def press_session(tmp_path, *, task="episode_alpha"):
    s = session_double(tmp_path)
    s.task_name = task
    s.grasp_trend_prefix = True
    s.task.step_lim = 100
    s.task.ownrobot.state[6] = 0.0
    s.native.last_obs = s.native.observation()
    s.model.fixed_openings = [0.0, 1.0]
    s.model.conditioner.current = condition("Press the left button one time.", [], 0)
    s.model._latest_progress_condition = s.model.conditioner.current
    s._press_profile = dict(
        goal=s._operation_goal(),
        arms=("left",),
        entry_step_id=0,
        outcome_verified=False,
    )
    s._prepare_fresh_system0_proposal()
    s._next_event = dict(
        type="INITIAL_REVIEW", layer="SUBTASK", blocking=True, evidence={}
    )
    s.publish("synthetic press occurrence")
    return s


def correct(s, steps=1):
    r = mixed_response(s, "eef", steps)
    r["target"]["left"]["position"][0] += 0.01
    r["target"]["left"]["gripper_closed"] = True
    r["assessment"]["execution_status"] = (
        "not_started" if s.task.take_action_cnt == 0 else "failed"
    )
    r["press_actions"] = None
    original = deepcopy(r)
    with s.bind_operation_review(r):
        reply = s.run_mixed_correction(r)
    assert r == original  # Execution does not rewrite the actor assessment.
    return reply


@pytest.mark.parametrize("steps", [1, 5])
@pytest.mark.parametrize("task", ["episode_alpha", "generic_transfer"])
def test_repeated_corrections_preserve_owner_candidate_and_goal(tmp_path, steps, task):
    s = press_session(tmp_path, task=task)
    active = deepcopy(s._condition_summary())
    for count in range(1, 5):
        inference = s.model.inference_count
        reply = correct(s, steps)
        assert s.owner == "system0" and not s.takeovers
        assert s.task.take_action_cnt == count * steps
        assert s.model.inference_count == inference + 1
        assert s.model.pending_actions and reply["packet"]["system0_proposal"]
        assert reply["packet"]["owner"] == "system0"
        assert len(s.reviews) == count
        assert s._condition_summary() == active
        assert not s.semantic_patches and not s.completion_events


def test_second_correction_with_uncertain_effect_does_not_escalate(tmp_path):
    s = press_session(tmp_path)
    correct(s)
    r = mixed_response(s, "eef", 1)
    r["target"]["left"]["gripper_closed"] = True
    r["assessment"]["execution_status"] = "uncertain"
    r["press_actions"] = None
    with s.bind_operation_review(r):
        s.run_mixed_correction(r)
    assert s.owner == "system0" and not s.takeovers
    assert s.task.take_action_cnt == 2
    assert "takeover" not in s.packet["allowed_decisions"]


def test_mixed_edit_and_eef_do_not_trigger_takeover(tmp_path):
    s = press_session(tmp_path)
    correct(s)
    r = mixed_response(s, "edit", 1)
    r["edit"]["left"]["delta_position"][0] = 0.001
    r["press_actions"] = None
    with s.bind_operation_review(r):
        s.run_mixed_correction(r)
    assert s.owner == "system0" and not s.takeovers
    assert s.task.take_action_cnt == 2


def test_explicit_evidenced_takeover_remains_available(tmp_path):
    s = press_session(tmp_path)
    correct(s)
    correct(s)
    assert s.owner == "system0" and not s.takeovers
    assert "takeover" in s.packet["allowed_decisions"]
    response = mixed_response(s, "takeover")
    response.update(reason=REPEATED, evidence=evidence(s))
    response["assessment"].update(execution_status="failed", intent_status="misaligned")
    before = s.task.take_action_cnt
    with s.bind_operation_review(response):
        s.start_mixed_takeover(response)
    assert s.owner == "gpt" and len(s.takeovers) == 1
    assert s.task.take_action_cnt == before


def test_native_terminal_still_wins_on_second_correction(tmp_path):
    s = press_session(tmp_path)
    s.task.step_lim = 2
    correct(s)
    reply = correct(s)
    assert reply["result"] is not None and s.finished
    assert s.task.take_action_cnt == 2 and not s.takeovers
