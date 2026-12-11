"""One Direct authorization covers a bounded measured waypoint, not task success."""

from copy import deepcopy
import numpy as np
import pytest

from event_trigger.engine.direct_waypoint import target_feedback
from support import composition
from test_successor_recurrence import transaction
from test_successor_correction import choose


def command(session, steps, **extra):
    targets = {
        arm: dict(
            position=list(pose["position"]),
            quaternion_wxyz=list(pose["quaternion_wxyz"]),
            gripper_closed=False,
        )
        for arm, pose in session._eef_summary().items()
    }
    targets["right"]["position"][0] += 0.024
    return dict(
        mode="eef",
        reason="Reach one selected clear waypoint",
        steps=steps,
        target=targets,
        **extra,
    )


def bounded_controller(session, failure_at=None):
    controller = session.native.controller
    propose, execute = controller.propose, controller.execute

    def bounded(target):
        proposal = propose(target)
        current = controller.entity.get_qpos()
        proposal["action"] = current + np.clip(
            proposal["action"] - current, -0.002, 0.002
        )
        return proposal

    def guarded(task, action):
        status = execute(task, action)
        if task.take_action_cnt == failure_at:
            status.update(tracking_ok=False, status="tracking_failed")
        return status

    controller.propose, controller.execute = bounded, guarded


def test_long_waypoint_stops_on_arrival_with_one_decision_and_causal_acks():
    with transaction() as (session, tools):
        bounded_controller(session)
        inferences = session.model.inference_count
        choose(tools, **command(session, 32, until_target=True))
        assert session.task.take_action_cnt == 12
        segment = session.segments[-1]
        assert segment["requested_steps"] == 32
        assert segment["executed_steps"] == 12
        assert segment["waypoint_execution"]["stop_reason"] == "target_reached"
        assert (
            segment["waypoint_execution"]["feedback"]["task_success_inferred"] is False
        )
        assert len(session._experience) == 12
        assert [r["after_step_id"] for r in session._experience] == list(range(1, 13))
        for row in session._experience:
            assert len(row["before_images"]) == len(row["after_images"]) == 3
        assert session.model.step_count == 12
        assert session.model.inference_count == inferences
        assert session.owner == "gpt"
        assert tools.request["eef_control_feedback"]["waypoint"]["reached"] is True
        assert tools.request["eef_control_feedback"]["steps_are_maximum_budget"] is True
        assert tools.request["previous_result"]["response"]["until_target"] is True
        assert (
            len([r for r in session.reviews if r["decision"] == "gpt_direct_eef"]) == 1
        )


@pytest.mark.parametrize(
    "budget,failure,expected,reason",
    [(7, None, 7, "authorized_budget_used"), (32, 6, 6, "execution_failed")],
)
def test_waypoint_honors_budget_and_existing_tracking_failure(
    budget, failure, expected, reason
):
    with transaction() as (session, tools):
        bounded_controller(session, failure)
        choose(tools, **command(session, budget, until_target=True))
        assert session.task.take_action_cnt == expected
        assert session.segments[-1]["waypoint_execution"]["stop_reason"] == reason


def test_legacy_exact_steps_preserved_and_long_motion_needs_explicit_authorization():
    with transaction() as (session, tools):
        with pytest.raises(composition().InputError):
            choose(tools, **command(session, 12))
        assert session.task.take_action_cnt == 0
        choose(tools, **command(session, 5))
        assert session.task.take_action_cnt == 5
        assert "waypoint_execution" not in session.segments[-1]


def test_arrival_checks_both_arms_rotation_and_finite_measurements():
    pose = dict(position=[0.0, 0.0, 0.0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
    actual = dict(left=deepcopy(pose), right=deepcopy(pose))
    target = deepcopy(actual)
    assert target_feedback(actual, target)["reached"]
    target["left"]["quaternion_wxyz"] = [0.0, 0.0, 0.0, 1.0]
    assert not target_feedback(actual, target)["reached"]
    target = deepcopy(actual)
    target["right"]["position"][0] = float("nan")
    assert not target_feedback(actual, target)["reached"]


def test_native_horizon_bounds_direct_budget_and_mixed_cannot_use_waypoint_option():
    with transaction() as (session, tools):
        session.task.step_lim = 8
        tools._packet(
            dict(result=None, packet=session.publish("Short remaining horizon"))
        )
        with pytest.raises(composition().InputError):
            choose(tools, **command(session, 9, until_target=True))
        assert session.task.take_action_cnt == 0
        session.owner, session.takeover = "system0", None
        tools._packet(
            dict(result=None, packet=session.publish("System0 owns the candidate"))
        )
        with pytest.raises(composition().InputError):
            choose(tools, **command(session, 5, until_target=True))
        assert session.task.take_action_cnt == 0
