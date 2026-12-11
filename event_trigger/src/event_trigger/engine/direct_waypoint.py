"""Measured arrival at one explicitly authorized Direct target, never task success."""

import math


def target_feedback(actual, target):
    errors = {}
    for arm in ("left", "right"):
        pose, goal = actual[arm], target[arm]
        a, b = pose["quaternion_wxyz"], goal["quaternion_wxyz"]
        norm = math.sqrt(sum(x * x for x in a) * sum(x * x for x in b))
        dot = abs(sum(x * y for x, y in zip(a, b))) / norm if norm > 0 else float("nan")
        rotation = 2 * math.acos(min(1.0, dot)) if math.isfinite(dot) else float("nan")
        errors[arm] = dict(
            position_m=math.dist(pose["position"], goal["position"]),
            rotation_rad=rotation,
        )
    # Arrival is deliberately tighter than bounded-command tracking. It says
    # nothing about contact, a held object, or an interaction's outcome.
    reached = all(
        math.isfinite(e["position_m"])
        and math.isfinite(e["rotation_rad"])
        and e["position_m"] <= 0.001
        and e["rotation_rad"] <= 0.01
        for e in errors.values()
    )
    return dict(
        reached=reached,
        errors=errors,
        position_tolerance_m=0.001,
        rotation_tolerance_rad=0.01,
        task_success_inferred=False,
    )
