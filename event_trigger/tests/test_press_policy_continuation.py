"""Uncertain press effects may permit exact policy motion, never fake outcomes."""

from copy import deepcopy

import pytest

from event_trigger.engine.press_cycles import observe, validate
from event_trigger.engine.press_policy_continuation import eligible, approved
from event_trigger.interaction_intent import press_action_schema
from event_trigger.launcher.correction_context import press_constraints
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    validate_shape,
)
from event_trigger.policy_agent.robodojo.io import InputError
from test_press_cycles import pose
from test_press_transaction import unloaded
from support import mixed_response, composition


def state():
    cycles = {"right": dict(start=0, low=1, low_z=0.47, end=2, after=2)}
    packet = dict(
        owner="system0",
        step_id=2,
        remaining_steps=30,
        press_review=dict(states={"right": "unloaded"}),
        mixed_control=dict(goals={"left": "press"}),
        current_eef={"left": pose(0.5), "right": pose(0.5)},
        system0_proposal=dict(
            proposal_id="exact",
            execution_limit=32,
            eef_trajectory=[{"left": pose(0.49), "right": pose(0.48)}],
        ),
    )
    response = dict(
        mode="approve",
        steps=1,
        press_actions={"right": "load"},
        assessment=dict(execution_status="uncertain", intent_status="aligned"),
    )
    return cycles, packet, response


def test_exact_policy_can_continue_without_successor_or_upward_edit():
    cycles, packet, response = state()
    before = deepcopy(cycles)
    bound = press_constraints(packet)
    assert bound["maximum_unedited_inspection_prefix"] == 0
    assert bound["policy_continuation"]["available"] is True
    assert bound["policy_continuation"]["maximum_exact_prefix"] == 1
    assert eligible(packet) and approved(cycles, packet, response)
    assert validate(cycles, packet, response) == {"right": "load"}
    assert cycles == before  # validation never consumes a real old attempt
    assert "pending_transition" not in packet


@pytest.mark.parametrize(
    "fault",
    [
        "edit",
        "eef",
        "failed",
        "misaligned",
        "direct",
        "grasp",
        "release",
        "loading",
        "unexecuted",
        "no_candidate",
        "fake_outcome",
        "empty_outcome",
        "verified_outcome",
    ],
)
def test_policy_permission_does_not_authorize_other_motion_or_missing_receipts(fault):
    cycles, packet, response = state()
    if fault in ("edit", "eef"):
        response["mode"] = fault
        response.update(
            edit={a: dict(delta_position=[0, 0, 0]) for a in ("left", "right")},
            target={a: pose(0.48) for a in ("left", "right")},
        )
    elif fault == "failed":
        response["assessment"]["execution_status"] = "failed"
    elif fault == "misaligned":
        response["assessment"]["intent_status"] = "misaligned"
    elif fault == "direct":
        packet["owner"] = "gpt"
    elif fault == "grasp":
        packet["mixed_control"]["goals"]["left"] = "acquire"
    elif fault == "release":
        packet["mixed_control"]["goals"]["left"] = "release"
    elif fault == "loading":
        packet["press_review"]["states"]["right"] = "loading"
    elif fault == "unexecuted":
        cycles["right"]["low"] = 0
    elif fault == "no_candidate":
        packet.pop("system0_proposal")
    elif fault == "fake_outcome":
        response["interaction_outcome"] = {"press_actuation_steps": {"right": 1}}
    elif fault == "empty_outcome":
        response["interaction_outcome"] = {}
    elif fault == "verified_outcome":
        packet["press_review"]["verified_outcome"] = {
            "press_actuation_steps": {"right": 1}
        }
    before = deepcopy(cycles)
    assert not approved(cycles, packet, response)
    with pytest.raises(ValueError):
        validate(cycles, packet, response)
    assert cycles == before


def test_undeclared_actual_unloaded_arm_keeps_its_bound():
    cycles, packet, response = state()
    response["press_actions"] = {"left": "load", "right": "inspect"}
    with pytest.raises(ValueError):
        validate(cycles, packet, response)
    packet["system0_proposal"]["eef_trajectory"][0]["right"] = pose(0.501)
    validate(cycles, packet, response)


def test_schema_adds_load_only_to_the_eligible_policy_branch():
    _, packet, _ = state()
    review = packet["press_review"]
    validate_shape(
        {"right": "load"}, press_action_schema(review, policy_continuation=True)
    )
    with pytest.raises(InputError):
        validate_shape({"right": "load"}, press_action_schema(review))


def test_ack_starts_new_attempt_once_and_retains_unverified_old_receipt():
    cycles, _, _ = state()
    old = deepcopy(cycles)
    context = dict(actions={"right": "load"}, policy_reloads=deepcopy(cycles))
    assert cycles == old
    row = dict(
        before_step_id=2,
        after_step_id=3,
        before_eef={"right": pose(0.5)},
        after_eef={"right": pose(0.48)},
    )
    observe(cycles, context, row)
    assert context["acknowledged_policy_reloads"] == old
    assert cycles["right"]["start"] == 2 and cycles["right"]["low"] == 3
    assert cycles["right"]["end"] is None
    row.update(
        before_step_id=3,
        after_step_id=4,
        before_eef={"right": pose(0.48)},
        after_eef={"right": pose(0.47)},
    )
    observe(cycles, context, row)
    assert cycles["right"]["start"] == 2 and cycles["right"]["low"] == 4
    assert "success" not in cycles["right"]


@pytest.mark.parametrize("execution_status", ["progressing", "uncertain"])
def test_native_exact_prefix_keeps_semantics_and_logs_only_after_actual_ack(
    unloaded, execution_status
):
    s = unloaded
    for action in s.model.pending_actions:
        action[2] = 0.08
    s.publish("Uncertain unloaded effect; aligned fresh policy load, no successor")
    response = mixed_response(s, "approve", 1)
    response.update(press_actions={"left": "load"})
    response["assessment"].update(
        execution_status=execution_status, intent_status="aligned"
    )
    actor = {
        k: response[k]
        for k in ("mode", "steps", "reason", "assessment", "press_actions")
    }
    ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
    response = ticket.bind(actor, s.packet)
    before_cycles, before_goal = (
        deepcopy(s._press_cycles()),
        deepcopy(s._condition_summary()),
    )
    expected = s.model.pending_actions[0].copy()
    with s.bind_operation_review(response):
        assert s._press_cycles() == before_cycles
        assert not any(
            e["event"] == "policy_continuation" for e in s.mixed_grasp_events
        )
        s.run_approved_policy(response)
    assert s.task.take_action_cnt == 3
    assert s._experience[-1]["executed_action"] == expected.tolist()
    assert s._condition_summary()["committed_idx"] == before_goal["committed_idx"]
    assert s._condition_summary()["current_subtask"] == before_goal["current_subtask"]
    assert s._press_cycles()["left"]["start"] == 2
    assert not s._press_profile["outcome_verified"]
    receipts = [e for e in s.mixed_grasp_events if e["event"] == "policy_continuation"]
    assert len(receipts) == 1 and receipts[0]["first_ack"] == 3
    assert receipts[0]["previous_attempts"] == before_cycles
    assert receipts[0]["effect_status"] == "unverified"
    assert "press_actuation_steps" not in receipts[0]
    assert not (s.output / "stage_commits.json").exists()


def test_native_stale_candidate_does_not_retire_attempt_or_move(unloaded):
    s = unloaded
    for action in s.model.pending_actions:
        action[2] = 0.08
    s.publish("Uncertain unloaded effect and current candidate")
    response = mixed_response(s, "approve", 1)
    response.update(press_actions={"left": "load"}, proposal_id="stale")
    response["assessment"].update(execution_status="uncertain", intent_status="aligned")
    before = deepcopy((s._press_profile, s._mixed_grasp, s.mixed_grasp_events))
    with pytest.raises(ValueError):
        with s.bind_operation_review(response):
            s.run_approved_policy(response)
    assert s.task.take_action_cnt == 2
    assert (s._press_profile, s._mixed_grasp, s.mixed_grasp_events) == before
