"""One causal own-motion reference for press evidence, never a control gate."""

import json
import math
from copy import deepcopy
from .interaction_geometry import coordinate, directions, lateral_distance, shifted
from pathlib import Path


def latest_reference(packet, records, commits):
    stage = packet.get("system05") or {}
    index, label = stage.get("committed_idx"), stage.get("current_subtask")
    stroke = (
        (packet.get("mixed_control") or {}).get("press_stroke")
        or (packet.get("press_review") or {}).get("stroke")
        or {}
    )
    arm = stroke.get("arm")
    if type(index) is not int or not label or arm not in ("left", "right"):
        return None
    # A historical journal can contain the decision made AT this very review.
    # Stage identity, not ACK equality, excludes that unobserved future commit.
    earlier = sorted(
        (
            r
            for r in commits
            if r.get("advance") is True
            and type(r.get("from_committed_idx")) is int
            and r["from_committed_idx"] < index
            and r.get("to_committed_idx", index + 1) <= index
            and r["at_step"] <= packet["step_id"]
        ),
        key=lambda r: r["at_step"],
    )
    matching = [
        r for r in earlier if (r.get("completed_subtasks") or [None])[-1] == label
    ]
    if not matching:
        return None
    previous = matching[-1]
    end = previous["at_step"]
    start = max((r["at_step"] for r in earlier if r["at_step"] < end), default=0)
    actual = [
        r
        for r in records
        if start < r["after_step_id"] <= end and arm in r.get("after_eef", {})
    ]
    if not actual:
        return None
    low = min(
        actual,
        key=lambda r: coordinate(
            r["after_eef"][arm]["position"], arm, directions(packet)
        ),
    )
    from .press_policy_trust import is_trusted

    basis = (
        "policy_trusted_unverified"
        if is_trusted(previous.get("evidence") or {})
        else "actor_claimed_completion"
    )
    return dict(
        stage_index=previous["from_committed_idx"],
        basis=basis,
        arm=arm,
        actual_ack_range=[start + 1, end],
        low_ack=low["after_step_id"],
        low_eef=deepcopy(low["after_eef"][arm]),
        interpretation="Previous same-label own-motion reference only, not contact or success truth. "
        "Compare target, actual arm, position and orientation in recorded RGB; a preparation "
        "dip over the target is not proof of reaching it. This pose is not a required depth.",
    )


def loading_context(packet, records):
    """Expose actual landmarks beside current unexecuted lows, without a verdict."""
    scope = packet.get("mixed_control") or {}
    stroke = (
        scope.get("press_stroke")
        or (packet.get("press_review") or {}).get("stroke")
        or {}
    )
    proposal = packet.get("system0_proposal") or {}
    trajectory = proposal.get("eef_trajectory") or []
    # Recorded actor_view_v2 inputs already carry the equivalent micrometre
    # table. Reuse that public representation; never query a scene for replay.
    if not trajectory and proposal.get("candidate_full_motion_table"):
        columns = proposal.get("candidate_motion_columns") or []
        current = packet.get("current_eef") or {}
        names = {
            hand: [f"{hand}_native_EEF_delta_um_{axis}" for axis in "xyz"]
            for hand in ("left", "right")
        }
        if all(
            hand in current and all(name in columns for name in names[hand])
            for hand in names
        ):
            trajectory = [
                {
                    hand: dict(
                        position=[
                            current[hand]["position"][i]
                            + row[columns.index(name)] / 1e6
                            for i, name in enumerate(names[hand])
                        ]
                    )
                    for hand in names
                }
                for row in proposal["candidate_full_motion_table"]
            ]
    arm = stroke.get("arm")
    if arm not in ("left", "right") or not trajectory:
        return None
    from .press_evidence import actual_samples

    actual = {
        s["ack"]: s["pose"]
        for s in actual_samples(
            records, scope.get("entry_step_id", 0), packet["step_id"], arm
        )
    }
    acks = stroke.get("acks", [])
    if not acks or any(ack not in actual for ack in acks):
        return None
    lows = {}
    for hand in ("left", "right"):
        available = [
            (i, row[hand]["position"])
            for i, row in enumerate(trajectory, 1)
            if hand in row and "position" in row[hand]
        ]
        if available:
            command, position = min(
                available,
                key=lambda pair: coordinate(pair[1], hand, directions(packet)),
            )
            lows[hand] = dict(
                command=command, position_mm=[round(x * 1000, 2) for x in position]
            )
    return dict(
        arm=arm,
        actual_landmarks_mm=[
            [ack, *[round(x * 1000, 2) for x in actual[ack]["position"]]]
            for ack in acks
        ],
        proposal_id=proposal.get("proposal_id"),
        unexecuted_candidate_lows=lows,
        loading_ack_range=stroke.get("loading_ack_range", [acks[0], acks[1]]),
        interpretation="Own-motion evidence locators only. A small down/up cycle and projected "
        "tool/cap overlap do not establish an at-target attempt. Read the actual contact "
        "geometry and remaining candidate together; these positions prove no button effect. "
        "Transient target motion can precede the deepest EEF ACK within the loading interval.",
    )


def reference_motion(packet, reference):
    """Signed own-pose differences, not a contact depth or action recommendation."""
    arm = reference.get("arm")
    current = (packet.get("current_eef") or {}).get(arm)
    earlier = reference.get("low_eef")
    context = (packet.get("press_review") or {}).get("loading_context") or {}
    candidate = (context.get("unexecuted_candidate_lows") or {}).get(arm)
    if (
        arm not in ("left", "right")
        or not current
        or not earlier
        or not candidate
        or type(reference.get("low_ack")) is not int
        or reference["low_ack"] >= packet["step_id"]
    ):
        return None
    a, b = current["position"], earlier["position"]
    c = [x / 1000 for x in candidate["position_mm"]]
    frames = directions(packet)
    za, zb, zc = [coordinate(p, arm, frames) for p in (a, b, c)]
    result = dict(
        current_to_reference_along_load_mm=round(1000 * (za - zb), 2),
        candidate_to_reference_along_load_mm=round(1000 * (zc - zb), 2),
        candidate_extra_loading_from_current_mm=round(1000 * (za - zc), 2),
        current_lateral_from_reference_mm=round(
            1000 * lateral_distance(a, b, arm, frames), 2
        ),
        candidate_lateral_from_reference_mm=round(
            1000 * lateral_distance(c, b, arm, frames), 2
        ),
    )
    if not all(math.isfinite(v) for v in result.values()):
        return None
    qa, qb = current.get("quaternion_wxyz"), earlier.get("quaternion_wxyz")
    if qa and qb:
        norm = math.sqrt(sum(x * x for x in qa) * sum(x * x for x in qb))
        if norm and math.isfinite(norm):
            dot = abs(sum(x * y for x, y in zip(qa, qb))) / norm
            result["current_orientation_from_reference_deg"] = round(
                math.degrees(2 * math.acos(min(1.0, dot))), 2
            )
    result["interpretation"] = (
        "Positive along-load values mean further travel along the declared "
        "loading direction. Compare current target and tool geometry before reusing an earlier "
        "pose; these are robot-motion differences, not a required depth or effect verdict."
    )
    return result


def attach(packet, records):
    if "press_review" not in packet:
        return
    context = loading_context(packet, records)
    if context:
        packet["press_review"]["loading_context"] = context
    manifest = (packet.get("episode_experience") or {}).get("manifest_path")
    if not isinstance(manifest, str):
        return
    journal = Path(manifest).parent.parent / "stage_commits.json"
    if journal.is_file():
        reference = latest_reference(packet, records, json.loads(journal.read_text()))
        if reference:
            comparison = reference_motion(packet, reference)
            if comparison:
                reference["motion_comparison"] = comparison
            packet["press_review"]["comparison_reference"] = reference
