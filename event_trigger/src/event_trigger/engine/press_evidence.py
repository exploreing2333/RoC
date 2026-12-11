"""Deterministic own-motion landmarks for an existing press review.

Travel is measured robot motion, never button travel or proof of actuation.
No scene state, camera model or additional observation is used.
"""

import math
from .interaction_geometry import coordinate, directions


LANDMARK_TRAVEL_M = 0.01


def actual_samples(records, entry_step, current_step, arm):
    samples = {}
    for row in records:
        if not entry_step < row["after_step_id"] <= current_step:
            continue
        for side in ("before", "after"):
            ack = row.get(f"{side}_step_id")
            pose = row.get(f"{side}_eef", {}).get(arm)
            if (
                ack is not None
                and entry_step <= ack <= current_step
                and pose is not None
            ):
                samples[ack] = dict(
                    ack=ack, pose=pose, images=row.get(f"{side}_images", [])
                )
    return [samples[ack] for ack in sorted(samples)]


def strokes(records, entry_step, current_step, arm, frames=None):
    rows = [
        r
        for r in records
        if entry_step < r["after_step_id"] <= current_step
        and arm in r.get("after_eef", {})
    ]
    if not rows:
        return []
    samples = []
    first = rows[0]
    if arm in first.get("before_eef", {}):
        samples.append(
            dict(
                ack=first["before_step_id"],
                pose=first["before_eef"][arm],
                images=first.get("before_images", []),
            )
        )
    samples.extend(
        dict(ack=r["after_step_id"], pose=r["after_eef"][arm], images=r["after_images"])
        for r in rows
    )
    z = [coordinate(s["pose"]["position"], arm, frames) for s in samples]
    peak = low = 0
    descending = False
    result = []

    def record(end, returned):
        # Use the nearest preceding local approach, not a remote home pose.
        before = next(
            (
                i
                for i in range(low - 1, peak - 1, -1)
                if z[i] - z[low] >= LANDMARK_TRAVEL_M
            ),
            peak,
        )
        result.append(
            dict(
                arm=arm,
                serial=len(result),
                returned=returned,
                start_ack=samples[peak]["ack"],
                samples=[samples[i] for i in (before, low, end)],
                excursion_m=z[peak] - z[low],
            )
        )

    for i in range(1, len(samples)):
        if not descending:
            if z[i] >= z[peak]:
                peak = low = i
            elif z[peak] - z[i] >= LANDMARK_TRAVEL_M:
                descending, low = True, i
        else:
            if z[i] < z[low]:
                low = i
            elif z[i] - z[low] >= LANDMARK_TRAVEL_M:
                record(i, True)
                peak = low = i
                descending = False
    if descending:
        record(len(samples) - 1, False)
    return result


def select_stroke(records, entry_step, current_step, press_arms, frames=None):
    """Motion-only fallback, never a claimed contact/attempt boundary."""
    candidates = []
    for arm in ("left", "right"):
        items = strokes(records, entry_step, current_step, arm, frames)
        if items:
            selected = items[-1]
            completed = [s for s in items if s["returned"]]
            # A policy continuation does not erase a correction in this same
            # unfinished stroke. Both native EEF and edited policy ACKs count.
            active_correction = any(
                selected["start_ack"] < r["after_step_id"] <= current_step
                and r.get("source") in ("GPT_ACTION", "GPT_SYSTEM0_EDIT")
                and arm in r.get("before_eef", {})
                and arm in r.get("after_eef", {})
                and coordinate(r["after_eef"][arm]["position"], arm, frames)
                < coordinate(r["before_eef"][arm]["position"], arm, frames)
                for r in records
            )
            if not selected["returned"] and completed and not active_correction:
                # Preserve the completed evidence during a later approach or
                # descent into a rest pose. Current RGB/EEF already describes
                # ongoing motion; do not relabel it as the completed stroke.
                selected = completed[-1]
            candidates.append(selected)
    if not candidates:
        return None
    # An intended arm with real travel takes precedence over unrelated motion.
    # A provisional wrong arm can still yield to the arm that actually moved.
    return max(
        candidates,
        key=lambda s: (
            s["arm"] in press_arms,
            s["samples"][1]["ack"],
            s["excursion_m"],
        ),
    )


def compact_stroke(stroke, frames=None):
    if stroke is None:
        return None
    arm = stroke["arm"]
    before, low, after = stroke["samples"]
    poses = [s["pose"] for s in (before, low, after)]
    rotation = []
    for a, b in zip(poses, poses[1:]):
        qa, qb = a.get("quaternion_wxyz"), b.get("quaternion_wxyz")
        if qa is None or qb is None:
            rotation.append(None)
        else:
            dot = abs(sum(x * y for x, y in zip(qa, qb)))
            rotation.append(round(math.degrees(2 * math.acos(min(1.0, dot))), 1))
    result = dict(
        arm=stroke["arm"],
        acks=[s["ack"] for s in (before, low, after)],
        eef_down_up_mm=[
            round(
                1000
                * (
                    coordinate(poses[0]["position"], arm, frames)
                    - coordinate(poses[1]["position"], arm, frames)
                ),
                1,
            ),
            round(
                1000
                * (
                    coordinate(poses[2]["position"], arm, frames)
                    - coordinate(poses[1]["position"], arm, frames)
                ),
                1,
            ),
        ],
        rotation_deg=rotation,
    )
    result["loading_ack_range"] = [
        stroke.get("start_ack", stroke.get("start", before["ack"])),
        low["ack"],
    ]
    if stroke.get("reference"):
        result["reference"] = stroke["reference"]
    return result


def stroke_from_summary(records, entry_step, current_step, summary):
    """Images and numeric evidence use the very same host-selected actual ACKs."""
    from event_trigger.policy_agent.robodojo.io import ControllerContractError

    arm = summary["arm"]
    by_ack = {
        s["ack"]: s for s in actual_samples(records, entry_step, current_step, arm)
    }
    try:
        samples = [by_ack[ack] for ack in summary["acks"]]
    except KeyError as error:
        raise ControllerContractError(
            "Press image landmark missing from actual history"
        ) from error
    if len(samples) != 3:
        raise ControllerContractError(
            "Press image landmarks require before/low/after ACKs"
        )
    return dict(arm=arm, samples=samples)
