"""Goal-independent direction handling and lazy instruction delivery contracts."""

from copy import deepcopy
import math
from pathlib import Path

import pytest

from support import mixed_response
import test_press_routine as routine_fixtures
from test_press_stroke import records
from event_trigger.engine import press_lowpoint, press_stroke, press_intent
from event_trigger.engine.interaction_geometry import coordinate, shifted, validate_directions
from event_trigger.paths import SKILL_ROOT
from event_trigger.policy_agent.robodojo.skill.instruction_delivery import (
    InstructionDelivery,
    CONDITIONAL,
)


@pytest.fixture(
    params=[
        (0.0, 0.0, -1.0),
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (math.sqrt(0.5), 0.0, -math.sqrt(0.5)),
    ]
)
def loading(request):
    fixture = routine_fixtures.PressRoutineTests()
    fixture.setUp()
    session = fixture.s
    vector = request.param
    session.task_name = "generic_interaction_with_unrelated_name"
    session._press_profile["loading_directions"] = {"left": list(vector)}
    # Same scalar motion and exact commands in another interaction direction.
    for action in [session.task.ownrobot.state, *session.model.pending_actions]:
        height = float(action[2])
        action[:3] = [-height * v for v in vector]
    session.native.last_obs = session.native.observation()
    session.publish("New exact candidate in the declared interaction direction")
    try:
        yield fixture, session, {"left": list(vector)}
    finally:
        fixture.doCleanups()


def loaded(fixture, session):
    expected = [a.tolist() for a in list(session.model.pending_actions)[:3]]
    fixture.run_policy()
    assert session.task.take_action_cnt == 3
    assert len(session.reviews) == 1
    assert session.current_event["type"] == "PRESS_LOW_POINT_REVIEW"
    assert [a.tolist() for a in session.task.actuator_calls] == expected
    del session.publish
    session._next_event = deepcopy(session.current_event)
    session.publish("Bound loading boundary")


def test_direction_changes_no_step_or_review_and_reuses_same_stroke(loading):
    fixture, session, frames = loading
    loaded(fixture, session)
    assert session.packet["press_review"]["loading_directions"] == frames
    before = (session.task.take_action_cnt, len(session.reviews))
    for _ in range(3):
        assert press_lowpoint.event(session)["type"] == "PRESS_LOW_POINT_REVIEW"
    assert (session.task.take_action_cnt, len(session.reviews)) == before
    reply = mixed_response(session, "approve", 1)
    reply.update(
        press_low_decision="visual_confirmed", press_actions={"left": "unload"}
    )
    reply["assessment"]["execution_status"] = "progressing"
    with session.bind_operation_review(reply):
        session.run_approved_policy(reply)
    receipt = press_lowpoint.confirmed(session)
    assert receipt["basis"] == "visual_displacement" and receipt["retreated"]
    assert not receipt["native_success_inferred"]
    assert press_lowpoint.candidates(session) == []


def test_loading_and_withdrawal_share_one_correction_in_bound_direction(loading):
    fixture, session, frames = loading
    loaded(fixture, session)
    old_goal = session._operation_goal()
    reply = mixed_response(session, "eef", 5)
    start = deepcopy(session._eef_summary())
    reply.update(
        press_low_decision="deepen",
        press_actions={"left": "load"},
        press_retreat=dict(load_steps=3, distance_m=0.015),
    )
    reply["target"]["left"]["position"] = shifted(
        start["left"]["position"], 0.012, "left", frames
    )
    for i, arm in enumerate(("left", "right")):
        reply["target"][arm]["gripper_closed"] = bool(session._grippers()[i] < 0.5)
    reply["assessment"].update(execution_status="uncertain", intent_status="aligned")
    with session.bind_operation_review(reply):
        session.run_mixed_correction(reply)
    receipt = press_lowpoint.confirmed(session)
    assert receipt["basis"] == "reviewed_loading_execution"
    assert receipt["effect_ack"] == 6 and receipt["retreated"]
    assert session.task.take_action_cnt == 8
    assert session._operation_goal() == old_goal
    assert session._eef_summary()["right"]["position"] == start["right"]["position"]
    assert coordinate(
        session._eef_summary()["left"]["position"], "left", frames
    ) == pytest.approx(0.073)
    assert len(session.reviews) == 2  # one original review and one selected correction


def test_direction_cannot_reinterpret_executed_occurrence(loading):
    fixture, session, frames = loading
    loaded(fixture, session)
    profile = deepcopy(session._press_profile)
    session.packet["operation_review"] = dict(
        target="current_subtask", press_arms=["left"]
    )
    reply = mixed_response(session, "approve", 1)
    reply.update(
        press_arms=["left"],
        loading_directions={"left": [-v for v in frames["left"]]},
        press_low_decision="preparation",
        press_actions=None,
    )
    with pytest.raises(ValueError, match="keeps its loading direction"):
        with session.bind_operation_review(reply):
            pytest.fail("Direction change reached execution")
    assert session._press_profile == profile and session.task.take_action_cnt == 3


def test_unrelated_motion_does_not_enable_interface(loading):
    fixture, session, _ = loading
    session._press_profile["arms"] = ()
    fixture.run_policy()
    assert session.task.take_action_cnt == 8
    assert not session.native.controller.requests


def test_motion_evidence_and_receipts_are_direction_covariant():
    base = records([0.1, 0.09, 0.08, 0.07, 0.075, 0.08])
    vector = [math.sqrt(0.5), math.sqrt(0.5), 0.0]
    frames = {"left": vector}
    rotated = deepcopy(base)
    for row in rotated:
        for side in ("before", "after"):
            height = row[side + "_eef"]["left"]["position"][2]
            row[side + "_eef"]["left"]["position"] = [-height * v for v in vector]
    a = press_stroke.active_stroke(base[:3], 0, 3, "left")
    b = press_stroke.active_stroke(rotated[:3], 0, 3, "left", frames)
    assert (a["start_ack"], a["low_ack"]) == (b["start_ack"], b["low_ack"])
    assert b["excursion_m"] == pytest.approx(a["excursion_m"])
    assert press_intent.receipt_candidates(
        base, 0, 5
    ) == press_intent.receipt_candidates(rotated, 0, 5, frames)


@pytest.mark.parametrize(
    "value",
    [
        {"left": [0, 0, 0]},
        {"left": [0, 0, 2]},
        {"right": [0, float("nan"), 1]},
        {"left": [True, 0, 0]},
        {"other": [1, 0, 0]},
    ],
)
def test_invalid_motion_metadata_cannot_reach_execution(value):
    with pytest.raises(ValueError):
        validate_directions(value)


def test_interface_delivery_is_metadata_driven_atomic_and_once_per_context():
    delivery = InstructionDelivery()
    initial = dict(
        owner="system0",
        initial_goal_review=True,
        instruction="Task label alone does not activate an interface",
        skill_route=dict(skill="robot-event-review"),
    )
    packet = delivery.prepare(initial, SKILL_ROOT)
    assert all(
        str(Path(SKILL_ROOT) / p) not in packet["input_guide"] for p in CONDITIONAL
    )
    delivery.commit()
    mixed = dict(
        owner="system0",
        mixed_control=dict(goals={"left": "press", "right": "acquire"}),
        press_review=dict(states={"left": "loading"}),
        skill_route=dict(skill="robot-grasp-mix"),
    )
    first = delivery.prepare(mixed, SKILL_ROOT)
    assert first == delivery.prepare(
        mixed, SKILL_ROOT
    )  # failed transport cannot consume rules
    assert all(str(Path(SKILL_ROOT) / p) in first["input_guide"] for p in CONDITIONAL)
    assert first["mixed_control"] == mixed["mixed_control"]
    delivery.commit()
    assert "input_guide" not in delivery.prepare(mixed, SKILL_ROOT)
    restored = InstructionDelivery().prepare(mixed, SKILL_ROOT)
    assert all(
        str(Path(SKILL_ROOT) / p) in restored["input_guide"] for p in CONDITIONAL
    )
