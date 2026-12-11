"""Small current pad coordinates expose own geometry without contact guesses."""

from copy import deepcopy
import json
import pytest
from event_trigger.engine.tool_contact_reference import attach


def packet():
    return dict(
        owner="gpt",
        current_eef={
            a: dict(position=[0, 0, 1], quaternion_wxyz=[1, 0, 0, 0])
            for a in ["left", "right"]
        },
        robot_tool_geometry=dict(
            arms={
                a: dict(
                    measured_finger_joints_m={
                        p + "_joint7": 0.034,
                        p + "_joint8": 0.032,
                    }
                )
                for a, p in [("left", "fl"), ("right", "fr")]
            }
        ),
    )


def test_measured_flat_midpoint_differs_from_nominal_and_tracks_actual_gap():
    value = packet()
    original = deepcopy(value)
    attach(value)
    for arm in ["left", "right"]:
        ref = value["current_eef"][arm]["distal_flat_contact_reference"]
        assert ref["midpoint_world_m"][0] == pytest.approx(0.14807, abs=1e-6)
        assert ref["inner_gap_m"] == pytest.approx(0.066, abs=1e-6)
        assert set(ref) == {"midpoint_world_m", "inner_gap_m"}
        assert (
            value["robot_tool_geometry"]["arms"][arm]["measured_finger_joints_m"]
            == original["robot_tool_geometry"]["arms"][arm]["measured_finger_joints_m"]
        )
    delta = len(json.dumps(value)) - len(json.dumps(original))
    assert delta < 400


def test_acquisition_can_use_root_measured_fingers_and_missing_data_is_not_guessed():
    value = packet()
    value["owner"] = "system0"
    value["mixed_control"] = dict(goals={"left": "acquire"})
    value["measured_finger_joints_m"] = {
        a: v.pop("measured_finger_joints_m")
        for a, v in value["robot_tool_geometry"]["arms"].items()
    }
    del value["measured_finger_joints_m"]["right"]
    attach(value)
    assert "distal_flat_contact_reference" in value["current_eef"]["left"]
    assert "distal_flat_contact_reference" not in value["current_eef"]["right"]


def test_routine_policy_packet_does_not_add_grasp_geometry_or_trigger_a_review():
    value = packet()
    value["owner"] = "system0"
    original = deepcopy(value)
    attach(value)
    assert value == original


@pytest.mark.parametrize("owner", ["gpt", "system0"])
def test_contact_reference_survives_all_actor_projections_without_body_geometry(owner):
    from event_trigger.engine.actor_observation import actor_observation
    from event_trigger.engine.camera_input import observation
    from event_trigger.engine.direct_input import direct_packet
    from event_trigger.engine.first_command_input import model_view

    value = packet()
    value.update(
        owner=owner,
        allowed_decisions=["eef"],
        system05={},
        episode_experience={},
        supervisor_history_path="/episode/history.json",
        images=[
            dict(camera=c, path="/episode/" + c + ".png")
            for c in ["cam_high", "cam_left_wrist", "cam_right_wrist"]
        ],
    )
    if owner == "system0":
        value["mixed_control"] = dict(goals={"left": "acquire"})
    attach(value)
    delivered = model_view(
        direct_packet(
            observation(
                actor_observation(
                    value,
                    policy_history=[],
                    transitions=[],
                    delivered_segments=0,
                    full_observation_path="/episode/full.json",
                )
            )
        )
    )
    assert "robot_tool_geometry" not in delivered
    for arm in ["left", "right"]:
        assert (
            delivered["current_eef"][arm]["distal_flat_contact_reference"]
            == value["current_eef"][arm]["distal_flat_contact_reference"]
        )
        assert json.dumps(delivered).count("distal_flat_contact_reference") == 2
