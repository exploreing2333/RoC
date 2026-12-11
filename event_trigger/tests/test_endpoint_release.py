from copy import deepcopy
import pytest
from support import composition
from test_direct_waypoint import bounded_controller, command
from test_successor_recurrence import transaction
from test_successor_correction import choose


def prepare(s, tools, steps=32):
    s.task.ownrobot.state[13] = 0.0
    s.native.last_obs = s.native.observation()
    s.publish("Synthetic closed hold before explicit placement")
    tools._packet(dict(result=None, packet=s.packet))
    r = command(s, steps, until_target=True)
    r["target"]["right"]["gripper_closed"] = True
    r["release_at_target"] = dict(arms=["right"], steps=3)
    return r


def test_arrival_then_opening_shares_one_decision_and_keeps_causal_history():
    with transaction() as (s, tools):
        r = prepare(s, tools)
        bounded_controller(s)
        choose(tools, **r)
        receipt = s.segments[-1]["endpoint_release"]
        assert receipt["arrival_step"] == 12
        assert s.task.take_action_cnt == 15 and receipt["executed_steps"] == 3
        assert receipt["completed"] and not receipt["object_success_inferred"]
        assert all(
            x["target"]["right"]["gripper_closed"] for x in s.segments[-1]["steps"][:12]
        )
        assert all(
            not x["target"]["right"]["gripper_closed"]
            for x in s.segments[-1]["steps"][12:]
        )
        assert all(
            len(x["before_images"]) == len(x["after_images"]) == 3
            for x in s._experience
        )
        assert tools.request["eef_control_feedback"]["endpoint_release"] == receipt
        assert len([r for r in s.reviews if r["decision"] == "gpt_direct_eef"]) == 1


def test_transport_and_endpoint_opening_share_one_budget():
    with transaction() as (s, tools):
        r = prepare(s, tools)
        bounded_controller(s)
        final = deepcopy(r["target"])
        r["target"]["right"]["position"][0] -= 0.016
        middle = deepcopy(r["target"])
        middle["right"]["position"][0] += 0.008
        r["transport_waypoints"] = [middle, final]
        choose(tools, **r)
        assert s.task.take_action_cnt == 15
        segment = s.segments[-1]
        assert segment["transport_execution"]["completed"]
        assert segment["endpoint_release"]["completed"]
        assert [
            r["step_id"] for r in segment["transport_execution"]["reached_waypoints"]
        ] == [4, 8, 12]


@pytest.mark.parametrize(
    "steps,failure,expected", [(8, None, 8), (14, None, 12), (32, 6, 6)]
)
def test_no_opening_on_failed_arrival_or_insufficient_remaining_budget(
    steps, failure, expected
):
    with transaction() as (s, tools):
        r = prepare(s, tools, steps)
        bounded_controller(s, failure)
        choose(tools, **r)
        assert s.task.take_action_cnt == expected
        assert not s.segments[-1]["endpoint_release"]["started"]
        assert all(
            x["target"]["right"]["gripper_closed"] for x in s.segments[-1]["steps"]
        )


@pytest.mark.parametrize(
    "invalid",
    [
        "not_direct",
        "no_until",
        "already_open",
        "bad_steps",
        "duplicate_arm",
        "unknown_field",
    ],
)
def test_invalid_release_is_rejected_before_any_motion(invalid):
    with transaction() as (s, tools):
        r = prepare(s, tools)
        if invalid == "not_direct":
            s.owner = "system0"
        elif invalid == "no_until":
            r.pop("until_target")
            r["steps"] = 5
        elif invalid == "already_open":
            r["target"]["right"]["gripper_closed"] = False
        elif invalid == "bad_steps":
            r["release_at_target"]["steps"] = 0
        elif invalid == "duplicate_arm":
            r["release_at_target"]["arms"] = ["right", "right"]
        else:
            r["release_at_target"]["extra"] = True
        with pytest.raises((ValueError, composition().InputError)):
            choose(tools, **r)
        assert s.task.take_action_cnt == 0 and s.task.actuator_calls == []
