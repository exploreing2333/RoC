"""Press review rejects zero-action decisions and preserves transactional state."""

from copy import deepcopy

import pytest

from support import session_double, mixed_response, composition
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    validate_shape,
)
from event_trigger.policy_agent.robodojo.io import InputError
from event_trigger.engine.press_cycles import review


@pytest.fixture
def unloaded(tmp_path):
    s = session_double(tmp_path)
    publish_snapshot = s.publish

    def publish(reason):
        packet = publish_snapshot(reason)
        if s._press_arms():
            packet["press_review"] = review(s._press_cycles())
        return packet

    s.publish = publish
    s.task.step_lim = 100
    s.task.ownrobot.state[[6, 13]] = 0.0
    s.task.ownrobot.state[[2, 9]] = 0.1
    s.native.last_obs = s.native.observation()
    s._press_profile = dict(
        goal=s._operation_goal(),
        arms=("left",),
        entry_step_id=0,
        outcome_verified=False,
        preparation_arms=("left", "right"),
    )
    s._prepare_fresh_system0_proposal()
    for i, action in enumerate(s.model.pending_actions):
        action[[6, 13]] = 0.0
        action[[2, 9]] = [0.08 if i == 0 else 0.11, 0.1]
    s._next_event = s._operation_event()
    s.publish("synthetic loading candidate")
    load = mixed_response(s, "approve", 1)
    load["press_actions"] = {"left": "load"}
    with s.bind_operation_review(load):
        s.run_approved_policy(load)
    for action in s.model.pending_actions:
        action[[6, 13]] = 0.0
        action[[2, 9]] = [0.11, 0.1]
    s.publish("synthetic unloading candidate")
    unload = mixed_response(s, "approve", 1)
    unload["press_actions"] = {"left": "unload"}
    with s.bind_operation_review(unload):
        s.run_approved_policy(unload)
    assert s.task.take_action_cnt == 2 and s._press_cycles()["left"]["end"] == 2
    for action in s.model.pending_actions:
        action[[6, 13]] = 0.0
        action[[2, 9]] = [0.11, 0.1]
    s.publish("synthetic exact continuation")
    return s


def combined(s, *, dz=0.03, phase="unload", receipt=1):
    response = mixed_response(s, "eef", 3)
    response.update(
        press_actions={"left": phase},
        interaction_outcome={"press_actuation_steps": {"left": receipt}},
    )
    response["assessment"].update(
        execution_status="recovered",
        intent_status="misaligned",
        execution_evidence="Synthetic target actuation was observed at ACK1 followed by actual retreat at ACK2",
    )
    response["target"]["left"]["position"][2] += dz
    response["target"]["left"]["gripper_closed"] = True
    response["target"]["right"]["gripper_closed"] = True
    return response


def bind(s, response):
    actor = {
        k: response[k]
        for k in (
            "mode",
            "steps",
            "reason",
            "assessment",
            "target",
            "press_actions",
            "interaction_outcome",
        )
    }
    ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
    validate_shape({"decision": actor}, ticket.schema)
    return ticket.bind(actor, s.packet)


def test_original_combined_old_completion_and_unload_rejects_before_motion(unloaded):
    s = unloaded
    response = bind(s, combined(s))
    before = deepcopy((s._press_profile, s._mixed_grasp, s._condition_summary()))
    with pytest.raises(
        ValueError, match="Unloading requires an actual loading attempt"
    ):
        with s.bind_operation_review(response):
            s.run_mixed_correction(response)
    assert s.task.take_action_cnt == 2
    assert (s._press_profile, s._mixed_grasp, s._condition_summary()) == before
    assert sum(row["source"] == "GPT_ACTION" for row in s._experience) == 0
    assert s._press_action_context is None


@pytest.mark.parametrize(
    "damage", ["renewed_descent", "wrong_arm", "unretreated_receipt", "unknown_receipt"]
)
def test_invalid_combined_transaction_rolls_back_without_motion_or_completion(
    unloaded, damage
):
    s = unloaded
    response = combined(s)
    if damage == "renewed_descent":
        response["target"]["left"]["position"][2] -= 0.04
    elif damage == "wrong_arm":
        response["press_actions"] = {"right": "unload"}
    elif damage == "unretreated_receipt":
        response["interaction_outcome"]["press_actuation_steps"]["left"] = 2
    else:
        response["interaction_outcome"]["press_actuation_steps"]["left"] = 0
    before = deepcopy((s._press_profile, s._mixed_grasp, s._condition_summary()))
    with pytest.raises((ValueError, InputError)):
        response = bind(s, response)
        with s.bind_operation_review(response):
            s.run_mixed_correction(response)
    assert s.task.take_action_cnt == 2
    assert (s._press_profile, s._mixed_grasp, s._condition_summary()) == before
    assert s._press_action_context is None


def test_original_rejected_combined_unload_never_dispatches_a_new_candidate(unloaded):
    s = unloaded
    for action in s.model.pending_actions:
        action[2] = 0.09
    s.publish("fresh native downstroke, not the EEF correction")
    response = bind(s, combined(s))
    before = deepcopy((s._press_profile, s._mixed_grasp, s._condition_summary()))
    with pytest.raises(
        ValueError, match="Unloading requires an actual loading attempt"
    ):
        with s.bind_operation_review(response):
            s.run_mixed_correction(response)
    assert s.task.take_action_cnt == 2
    assert (s._press_profile, s._mixed_grasp, s._condition_summary()) == before


def test_original_unloaded_schema_rejects_new_load_even_with_old_outcome(unloaded):
    s = unloaded
    for action in s.model.pending_actions:
        action[2] = 0.09
    s.publish("new explicit press after actual verified old effect")
    response = combined(s, dz=-0.01, phase="load")
    ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
    actor = {
        k: response[k]
        for k in (
            "mode",
            "steps",
            "reason",
            "assessment",
            "target",
            "press_actions",
            "interaction_outcome",
        )
    }
    with pytest.raises(InputError):
        validate_shape({"decision": actor}, ticket.schema)
    without = dict(actor)
    without.pop("interaction_outcome")
    with pytest.raises(InputError):
        validate_shape({"decision": without}, ticket.schema)
    assert s.task.take_action_cnt == 2
    assert s._press_cycles()["left"]["start"] == 0
    assert s._press_profile["outcome_verified"] is False


def test_acknowledged_cross_arm_retry_rebinds_goal_without_erasing_failure(unloaded):
    s = unloaded
    response = mixed_response(s, "eef", 1)
    response["assessment"].update(execution_status="failed", intent_status="misaligned")
    response["press_actions"] = {"right": "retry_failed"}
    response["target"]["right"]["position"][2] -= 0.01
    old = deepcopy(s._press_cycles()["left"])
    with s.bind_operation_review(response):
        assert s._press_arms() == {"left"}
        s.run_mixed_correction(response)
    assert s.task.take_action_cnt == 3
    assert s._press_arms() == {"right"}
    assert set(s._press_cycles()) == {"right"}
    scope = s._mixed_grasp_scope()
    assert scope["goals"] == {"right": "press"}
    assert set(scope["press_motion"]) == {"right"}
    receipt = next(
        row for row in s.mixed_grasp_events if row["event"] == "failed_press_retry"
    )
    assert receipt["previous_attempts"]["right"] == dict(source="left", attempt=old)
    assert receipt["first_ack"] == 3


def test_rejected_cross_arm_retry_does_not_rebind(unloaded):
    s = unloaded
    response = mixed_response(s, "eef", 1)
    response["assessment"].update(
        execution_status="uncertain", intent_status="misaligned"
    )
    response["press_actions"] = {"right": "retry_failed"}
    before = deepcopy((s._press_profile, s._mixed_grasp))
    with pytest.raises(ValueError, match="evidenced failed execution"):
        with s.bind_operation_review(response):
            s.run_mixed_correction(response)
    assert s.task.take_action_cnt == 2
    assert (s._press_profile, s._mixed_grasp) == before
