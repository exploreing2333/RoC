"""Occurrence-bound translation geometry, independent of task names and effects.

Motion locates evidence and constrains a reviewed continuation; it never proves
contact or completion. Legacy ``*_z`` scalars are negative loading projections.
The default preserves the existing vertical interface and recorded trajectories.
"""

import math

DEFAULT_DIRECTION = (0.0, 0.0, -1.0)


def validate_directions(value):
    if not isinstance(value, dict) or set(value) - {"left", "right"}:
        raise ValueError("loading_directions must map robot arms to world unit vectors")
    result = {}
    for arm, vector in value.items():
        if (
            not isinstance(vector, (list, tuple))
            or len(vector) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)
            or abs(math.sqrt(sum(v * v for v in vector)) - 1) > 1e-6
        ):
            raise ValueError("Each loading direction must be a finite unit vector")
        norm = math.sqrt(sum(v * v for v in vector))
        result[arm] = [float(v) / norm for v in vector]
    return result


def directions(source):
    if isinstance(source, dict):
        return (source.get("press_review") or {}).get(
            "loading_directions", source.get("loading_directions", {})
        )
    profile = getattr(source, "_press_profile", None) or {}
    return profile.get("loading_directions", {})


def direction(arm, frames=None):
    return (frames or {}).get(arm, DEFAULT_DIRECTION)


def coordinate(position, arm, frames=None):
    vector = direction(arm, frames)
    if tuple(vector) == DEFAULT_DIRECTION:
        return float(position[2])
    return -sum(float(p) * v for p, v in zip(position, vector))


def lateral_distance(a, b, arm, frames=None):
    if tuple(direction(arm, frames)) == DEFAULT_DIRECTION:
        return math.dist(a[:2], b[:2])
    delta = [x - y for x, y in zip(a, b)]
    along = sum(x * v for x, v in zip(delta, direction(arm, frames)))
    return math.sqrt(
        sum((x - along * v) ** 2 for x, v in zip(delta, direction(arm, frames)))
    )


def shifted(position, distance, arm, frames=None):
    """Positive distance continues loading; negative distance withdraws."""
    return [float(p) + distance * v for p, v in zip(position, direction(arm, frames))]


def bind_directions(prior, value, *, same_goal, step):
    frames = validate_directions(value)
    old = prior.get("loading_directions", {}) if same_goal else {}
    changed = any(
        tuple(direction(a, old)) != tuple(direction(a, frames))
        for a in ("left", "right")
    )
    if (
        same_goal
        and changed
        and prior.get("arms")
        and step > prior.get("entry_step_id", step)
    ):
        raise ValueError(
            "An executed interaction keeps its loading direction until the occurrence ends"
        )
    return frames
