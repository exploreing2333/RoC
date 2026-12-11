"""An actor-selected load/retreat inside the existing five-ACK EEF budget.

Measured target convergence gates only the preauthorized retreat. This module
never judges button motion, counts an occurrence or commits a successor.
"""

from copy import deepcopy
from .interaction_geometry import coordinate, directions, lateral_distance, shifted
import math

TARGET_TOLERANCE_M = 0.002


def eligible(owner, scope):
    """One state predicate for offered and executed combined withdrawal."""
    return owner == "system0" and all(
        goal == "press" for goal in (scope or {}).get("goals", {}).values()
    )


def schema():
    return dict(
        anyOf=[
            dict(type="null"),
            dict(
                type="object",
                properties=dict(
                    load_steps=dict(type="integer", minimum=1, maximum=4),
                    distance_m=dict(type="number", minimum=0.004, maximum=0.03),
                ),
                required=["load_steps", "distance_m"],
                additionalProperties=False,
            ),
        ],
        description="Optional press-only EEF load then withdrawal opposite the bound loading direction in ONE existing 1..5-ACK correction. "
        "load_steps must be less than steps; remaining ACKs retreat by distance_m from the loading target. "
        "The host withholds retreat if measured loading-target error exceeds 2 mm. "
        "Choose a sufficient loading target upfront; this tolerance is robot tracking, never a button-success test. "
        "Null keeps the original one-target EEF operation. An explicitly bound after_press_successor may commit after confirmed loading and actual retreat; otherwise semantic review remains event-driven.",
    )


def targets(session, response, original):
    spec = response.get("press_retreat")
    if spec is None:
        return original
    actions = response.get("press_actions") or {}
    scope = session._mixed_grasp_scope() or {}
    if (
        response.get("mode") != "eef"
        or not eligible(session.owner, scope)
        or not actions
        or set(actions) - session._press_arms()
        or any(p not in ("load", "retry_failed") for p in actions.values())
    ):
        raise ValueError(
            "A combined retreat requires a local press-only EEF loading correction"
        )
    if not isinstance(spec, dict) or set(spec) != {"load_steps", "distance_m"}:
        raise ValueError("Press retreat requires load_steps and distance_m")
    count, distance = spec["load_steps"], spec["distance_m"]
    if (
        type(count) is not int
        or not 1 <= count < response["steps"] <= 5
        or type(distance) not in (int, float)
        or not math.isfinite(distance)
        or not 0.004 <= distance <= 0.03
    ):
        raise ValueError(
            "Press retreat must fit the existing five-ACK correction budget"
        )
    target = deepcopy(response["target"])
    for arm in actions:
        target[arm]["position"] = shifted(
            target[arm]["position"], -distance, arm, directions(session)
        )
    return [deepcopy(response["target"]) for _ in range(count)] + [
        deepcopy(target) for _ in range(response["steps"] - count)
    ]


def before_target(session, response, index, segment):
    spec = response.get("press_retreat")
    if spec is None or index != spec["load_steps"]:
        return True
    current = session._eef_summary()
    errors = {
        arm: math.dist(current[arm]["position"], response["target"][arm]["position"])
        for arm in response["press_actions"]
    }
    reached = all(error <= TARGET_TOLERANCE_M for error in errors.values())
    if response.get("press_low_decision") == "deepen":
        from .press_lowpoint import loading_result

        reached = loading_result(session, response) and reached
    segment["press_recovery"] = dict(
        load_end_ack=int(session.task.take_action_cnt),
        loading_target_errors_m=errors,
        loading_target_reached=reached,
        retreat_authorized=reached,
        visual_outcome_inferred=False,
    )
    if reached:
        # This same bound response preauthorized both phases. Actual ACKs alone
        # update the cycle; the current occurrence and completed memory persist.
        session._press_action_context["actions"] = {
            arm: "unload" for arm in response["press_actions"]
        }
    return reached
