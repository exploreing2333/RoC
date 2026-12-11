"""One explicit transport decision; retain causal ACKs and observation boundaries."""

from copy import deepcopy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from support import composition
from test_successor_recurrence import transaction
from test_successor_correction import choose
from test_direct_waypoint import bounded_controller, command


def path_command(session, steps=32):
    result = command(session, steps, until_target=True)
    origin = session._eef_summary()["right"]["position"][0]
    result["target"]["right"]["position"][0] = origin + 0.008
    result["transport_waypoints"] = []
    for distance in (0.016, 0.024):
        pose = deepcopy(result["target"])
        pose["right"]["position"][0] = origin + distance
        result["transport_waypoints"].append(pose)
    return result


def test_one_path_matches_three_authorizations_with_full_actual_history():
    with transaction() as (session, tools):
        bounded_controller(session)
        action = path_command(session)
        inferences = session.model.inference_count
        choose(tools, **action)
        actual = [r["executed_action"] for r in session._experience]
        assert len(actual) == 12
        assert session.model.inference_count == inferences
        assert (
            len([r for r in session.reviews if r["decision"] == "gpt_direct_eef"]) == 1
        )
        receipt = session.segments[-1]["transport_execution"]
        assert receipt["completed"] and receipt["stop_reason"] == "path_reached"
        assert [r["step_id"] for r in receipt["reached_waypoints"]] == [4, 8, 12]
        assert receipt["unexecuted_waypoints"] == []
        assert not receipt["task_success_inferred"] and not receipt["automatic_resume"]
        assert tools.request["eef_control_feedback"]["transport_execution"] == receipt
        assert session.owner == "gpt"
        for i, row in enumerate(session._experience):
            assert row["before_step_id"] == i and row["after_step_id"] == i + 1
            assert len(row["before_images"]) == len(row["after_images"]) == 3
    with transaction() as (session, tools):
        bounded_controller(session)
        for target in [action["target"], *action["transport_waypoints"]]:
            choose(
                tools,
                mode="eef",
                reason="Continue the authorized clear transport",
                steps=32,
                until_target=True,
                target=target,
            )
        assert [r["executed_action"] for r in session._experience] == actual
        assert (
            len([r for r in session.reviews if r["decision"] == "gpt_direct_eef"]) == 3
        )


@pytest.mark.parametrize(
    "budget,failure,expected,stop",
    [(5, None, 5, "authorized_budget_used"), (32, 6, 6, "execution_failed")],
)
def test_partial_path_stops_without_replaying_or_inferring_completion(
    budget, failure, expected, stop
):
    with transaction() as (session, tools):
        bounded_controller(session, failure)
        choose(tools, **path_command(session, budget))
        receipt = session.segments[-1]["transport_execution"]
        assert session.task.take_action_cnt == expected
        assert not receipt["completed"] and receipt["stop_reason"] == stop
        assert len(receipt["reached_waypoints"]) == 1
        assert len(receipt["unexecuted_waypoints"]) == 2
        assert not session.model.pending_actions


@pytest.mark.parametrize(
    "invalid",
    ["distance", "gripper", "rotation", "nan", "no_until", "mixed", "horizon"],
)
def test_invalid_late_leg_or_authorization_fails_before_first_ack(invalid):
    with transaction() as (session, tools):
        action = path_command(session)
        pose = action["transport_waypoints"][-1]["right"]
        if invalid == "distance":
            pose["position"][0] += 0.1
        if invalid == "gripper":
            pose["gripper_closed"] = True
        if invalid == "rotation":
            pose["quaternion_wxyz"] = (
                Rotation.from_rotvec([0.36, 0, 0]).as_quat()[[3, 0, 1, 2]].tolist()
            )
        if invalid == "nan":
            pose["position"][0] = float("nan")
        if invalid == "no_until":
            action.pop("until_target")
            action["steps"] = 5
        if invalid == "mixed":
            session.owner = "system0"
        if invalid == "horizon":
            session.task.step_lim = 8
        before = len(session.reviews)
        with pytest.raises((composition().InputError, ValueError)):
            choose(tools, **action)
        assert session.task.take_action_cnt == 0
        assert len(session.reviews) == before


def test_rejected_proposal_does_not_advance_to_following_waypoints():
    with transaction() as (session, tools):
        bounded_controller(session)
        propose = session.native.controller.propose

        def reject(target):
            proposal = propose(target)
            if session.task.take_action_cnt == 4:
                proposal.update(
                    accepted=False,
                    controller_status=dict(accepted=False, status="self_collision"),
                )
            return proposal

        session.native.controller.propose = reject
        choose(tools, **path_command(session))
        assert session.task.take_action_cnt == 4
        assert (
            session.segments[-1]["transport_execution"]["stop_reason"]
            == "execution_failed"
        )
        assert (
            len(session.segments[-1]["transport_execution"]["reached_waypoints"]) == 1
        )


def test_native_terminal_and_measured_bounds_interrupt_the_path():
    with transaction() as (session, tools):
        bounded_controller(session)
        execute = session.native.controller.execute

        def terminal(task, action):
            status = execute(task, action)
            if task.take_action_cnt == 5:
                task.eval_success = True
            return status

        session.native.controller.execute = terminal
        choose(tools, **path_command(session))
        assert session.task.take_action_cnt == 5
        assert (
            session.segments[-1]["transport_execution"]["stop_reason"]
            == "native_terminal"
        )
    with transaction() as (session, tools):
        action = path_command(session)
        action["transport_waypoints"] = [deepcopy(action["target"])]
        action["transport_waypoints"][0]["right"]["position"][0] += 0.05
        execute = session.native.controller.execute

        def undershoot(task, value):
            value = value.copy()
            value[7] -= 0.0008
            return execute(task, value)

        session.native.controller.execute = undershoot
        choose(tools, **action)
        assert session.task.take_action_cnt == 1
        assert (
            session.segments[-1]["transport_execution"]["stop_reason"]
            == "measured_leg_outside_bounds"
        )


def rotating_controller(session, failure_at=None, rotation_step=0.06):
    """Measured pose double: finite translation/rotation progress per ACK."""
    controller = session.native.controller
    propose, execute, observe = (
        controller.propose,
        controller.execute,
        session.task.get_obs,
    )

    def proposal(target):
        value = propose(target)
        current = controller.entity.get_qpos()
        for arm, offset in (("left", 0), ("right", 7)):
            q = np.asarray(target[arm]["quaternion_wxyz"])
            desired = Rotation.from_quat(q[[1, 2, 3, 0]]).as_rotvec()
            value["action"][offset : offset + 3] = current[
                offset : offset + 3
            ] + np.clip(
                value["action"][offset : offset + 3] - current[offset : offset + 3],
                -0.002,
                0.002,
            )
            value["action"][offset + 3 : offset + 6] = current[
                offset + 3 : offset + 6
            ] + np.clip(
                desired - current[offset + 3 : offset + 6],
                -rotation_step,
                rotation_step,
            )
        return value

    def observation():
        value = observe()
        state = controller.entity.get_qpos()
        value["eef_quaternions_wxyz"] = np.asarray(
            [
                Rotation.from_rotvec(state[offset + 3 : offset + 6]).as_quat()[
                    [3, 0, 1, 2]
                ]
                for offset in (0, 7)
            ]
        )
        return value

    def guarded(task, action):
        value = execute(task, action)
        if task.take_action_cnt == failure_at:
            value.update(tracking_ok=False, status="tracking_failed")
        return value

    controller.propose, controller.execute = proposal, guarded
    session.task.get_obs = observation
    session.native.last_obs = session.native.observation()


def rotation_path(session, steps=32):
    response = path_command(session, steps)
    for target, angle in zip(
        [response["target"], *response["transport_waypoints"]], (0.24, 0.48, 0.72)
    ):
        target["right"]["quaternion_wxyz"] = (
            Rotation.from_rotvec([angle, 0, 0]).as_quat()[[3, 0, 1, 2]].tolist()
        )
    return response


def test_rotation_path_matches_separate_decisions_and_preserves_every_ack():
    with transaction() as (session, tools):
        rotating_controller(session)
        response = rotation_path(session)
        inferences = session.model.inference_count
        choose(tools, **response)
        actual = [r["executed_action"] for r in session._experience]
        assert len(actual) == 12
        receipt = session.segments[-1]["transport_execution"]
        assert receipt["completed"] and not receipt["automatic_resume"]
        assert not receipt["task_success_inferred"]
        assert [r["step_id"] for r in receipt["reached_waypoints"]] == [4, 8, 12]
        assert session.model.inference_count == inferences
        assert session.owner == "gpt"
        assert (
            len([r for r in session.reviews if r["decision"] == "gpt_direct_eef"]) == 1
        )
        for i, row in enumerate(session._experience):
            assert (row["before_step_id"], row["after_step_id"]) == (i, i + 1)
            assert len(row["before_images"]) == len(row["after_images"]) == 3
    with transaction() as (session, tools):
        rotating_controller(session)
        for target in [response["target"], *response["transport_waypoints"]]:
            choose(
                tools,
                mode="eef",
                reason="Continue the selected clear pose path",
                target=target,
                until_target=True,
                steps=32,
            )
        assert [r["executed_action"] for r in session._experience] == actual
        assert (
            len([r for r in session.reviews if r["decision"] == "gpt_direct_eef"]) == 3
        )


@pytest.mark.parametrize(
    "budget,failure,expected,stop",
    [(5, None, 5, "authorized_budget_used"), (32, 6, 6, "execution_failed")],
)
def test_rotation_path_retains_budget_and_tracking_interruptions(
    budget, failure, expected, stop
):
    with transaction() as (session, tools):
        rotating_controller(session, failure)
        choose(tools, **rotation_path(session, budget))
        receipt = session.segments[-1]["transport_execution"]
        assert session.task.take_action_cnt == expected
        assert receipt["stop_reason"] == stop and not receipt["completed"]
        assert len(receipt["reached_waypoints"]) == 1
        assert len(receipt["unexecuted_waypoints"]) == 2


def test_measured_rotation_error_cannot_weaken_next_leg_bound():
    with transaction() as (session, tools):
        rotating_controller(session, rotation_step=1.0)
        response = rotation_path(session)
        response["transport_waypoints"] = response["transport_waypoints"][:1]
        for target, angle in zip(
            [response["target"], *response["transport_waypoints"]], (0.2, 0.55)
        ):
            target["right"]["position"] = session._eef_summary()["right"]["position"]
            target["right"]["quaternion_wxyz"] = (
                Rotation.from_rotvec([angle, 0, 0]).as_quat()[[3, 0, 1, 2]].tolist()
            )
        execute = session.native.controller.execute

        def undershoot(task, value):
            value = value.copy()
            value[10] -= 0.008
            return execute(task, value)

        session.native.controller.execute = undershoot
        choose(tools, **response)
        assert session.task.take_action_cnt == 1
        receipt = session.segments[-1]["transport_execution"]
        assert receipt["stop_reason"] == "measured_leg_outside_bounds"
        assert len(receipt["reached_waypoints"]) == 1


def test_rotation_path_stops_at_native_terminal_before_next_waypoint():
    with transaction() as (session, tools):
        rotating_controller(session)
        execute = session.native.controller.execute

        def terminal(task, action):
            result = execute(task, action)
            if task.take_action_cnt == 5:
                task.eval_success = True
            return result

        session.native.controller.execute = terminal
        choose(tools, **rotation_path(session))
        assert session.task.take_action_cnt == 5
        assert (
            session.segments[-1]["transport_execution"]["stop_reason"]
            == "native_terminal"
        )


def test_rotation_path_preserves_collision_rejection_before_the_next_ack():
    with transaction() as (session, tools):
        rotating_controller(session)
        propose = session.native.controller.propose

        def reject(target):
            value = propose(target)
            if session.task.take_action_cnt == 4:
                value.update(
                    accepted=False,
                    controller_status=dict(accepted=False, status="self_collision"),
                )
            return value

        session.native.controller.propose = reject
        choose(tools, **rotation_path(session))
        assert session.task.take_action_cnt == 4
        assert (
            session.segments[-1]["transport_execution"]["stop_reason"]
            == "execution_failed"
        )


def test_rotation_path_opens_only_at_the_reached_final_pose():
    with transaction() as (session, tools):
        session.native.entity.state[13] = 0.0
        rotating_controller(session)
        tools._packet(
            dict(
                result=None,
                packet=session.publish("Measured closed hand on a clear route"),
            )
        )
        response = rotation_path(session)
        for target in [response["target"], *response["transport_waypoints"]]:
            target["right"]["gripper_closed"] = True
        response["release_at_target"] = dict(arms=["right"], steps=3)
        choose(tools, **response)
        segment = session.segments[-1]
        assert session.task.take_action_cnt == 15
        assert segment["transport_execution"]["completed"]
        assert segment["endpoint_release"]["completed"]
        assert all(
            row["target"]["right"]["gripper_closed"] for row in segment["steps"][:12]
        )
        assert all(
            not row["target"]["right"]["gripper_closed"]
            for row in segment["steps"][12:]
        )
        assert all(
            row["target"]["right"]["quaternion_wxyz"]
            == response["transport_waypoints"][-1]["right"]["quaternion_wxyz"]
            for row in segment["steps"][12:]
        )
