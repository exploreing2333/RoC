"""Explicit Direct pose paths, with one shared ACK budget and bounded legs."""

from copy import deepcopy
import math

ARMS = ("left", "right")
MAX_ADDITIONAL_WAYPOINTS = 7


def validate_path(response, packet, current_eef, grippers, owner):
    """Validate the entire authorization before motion, not just its first leg."""
    if "transport_waypoints" not in response:
        return [response["target"]]
    if owner != "gpt" or response.get("until_target") is not True:
        raise ValueError(
            "Transport waypoints require exclusive Direct until_target=true"
        )
    extra = response["transport_waypoints"]
    if not isinstance(extra, list) or not 1 <= len(extra) <= MAX_ADDITIONAL_WAYPOINTS:
        raise ValueError(
            "Transport requires 1..7 additional explicit dual-arm waypoints"
        )
    from event_trigger.policy_agent.robodojo.robodojo_server.gpt_only_client import (
        validate_action,
    )

    previous = current_eef
    targets = deepcopy([response["target"], *extra])
    for target in targets:
        validate_action(
            dict(response, mode="eef", target=target),
            dict(packet, current_eef=previous),
        )
        for index, arm in enumerate(ARMS):
            pose = target[arm]
            if set(pose) - {
                "position",
                "quaternion_wxyz",
                "gripper_closed",
                "gripper_opening",
            }:
                raise ValueError("Unknown transport waypoint fields")
            command = pose.get("gripper_opening", float(not pose["gripper_closed"]))
            if (
                not math.isfinite(command)
                or abs(command - grippers[index]) > 1e-9
                or pose["gripper_closed"] != bool(grippers[index] < 0.5)
            ):
                raise ValueError("Transport cannot open or close a gripper")
        # validate_action bounds both translation and rotation from the prior
        # pose. Execution rechecks those bounds from measured state before each
        # ACK, with the existing swept robot-collision and tracking guards.
        previous = target
    return targets


def validate_measured_leg(response, packet, measured, target):
    """Arrival tolerance cannot weaken the existing measured 5 cm/0.35 rad gate."""
    from event_trigger.policy_agent.robodojo.robodojo_server.gpt_only_client import (
        validate_action,
    )

    validate_action(
        dict(response, mode="eef", target=target), dict(packet, current_eef=measured)
    )
