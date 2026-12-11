"""Declared button intent gates local descent review; motion proves no effect."""

from .interaction_geometry import coordinate, directions


MEASURED_PHASE_DEADBAND_M = 0.0001


def descent_cues(current_eef, trajectory, declared_arms, frames=None):
    """Inspect only the immediate three commands of the valid current candidate.

    These robot-motion tolerances locate an inspection boundary, never a button
    depth or actuation threshold. Ordinary grasp descent has no declaration.
    """
    result = []
    for arm in sorted(declared_arms):
        positions = [current_eef[arm]["position"]]
        positions += [row[arm]["position"] for row in trajectory[:3]]
        if len(positions) < 2:
            continue
        down = [
            coordinate(a, arm, frames) - coordinate(b, arm, frames)
            for a, b in zip(positions, positions[1:])
        ]
        immediate = down[0] >= 0.002
        sustained = len(down) == 3 and min(down) >= 0.0005 and sum(down) >= 0.002
        if immediate or sustained:
            result.append(
                dict(
                    arm=arm,
                    kind="declared_button_descent",
                    action_offset=0,
                    inspected_commands=1 if immediate else 3,
                )
            )
    return result


def outcome_review_due(packet):
    """Use existing events; no timer, task-name match or additional inference."""
    if packet.get("pending_transition") or packet.get("task_completion_review"):
        return True
    event = packet.get("supervisor_event") or {}
    events = [event, *event.get("additional_events", [])]
    return any(
        e.get("layer") == "SUBTASK"
        and e.get("type") != "INITIAL_REVIEW"
        and e.get("blocking")
        for e in events
    )


def update_motion(phase, z):
    """Measured descent/retreat only; neither is proof of target actuation."""
    if not phase["descended"] or phase["retreated"]:
        phase["anchor_z"] = max(phase["anchor_z"], z)
        if phase["anchor_z"] - z >= MEASURED_PHASE_DEADBAND_M:
            phase.update(descended=True, retreated=False, anchor_z=z)
    else:
        phase["anchor_z"] = min(phase["anchor_z"], z)
        if z - phase["anchor_z"] >= MEASURED_PHASE_DEADBAND_M:
            phase.update(retreated=True, anchor_z=z)


def receipt_candidates(records, entry_step, current_step, frames=None):
    """ACKs with actual preceding descent and subsequent rise, never effect proof.

    The actor identifies the acting arm. An earlier intent declaration may have
    named the wrong arm and cannot manufacture that arm's actuation.
    """
    rows = [r for r in records if entry_step < r["after_step_id"] <= current_step]
    result = {arm: set() for arm in ("left", "right")}
    if not rows:
        return result
    for arm in result:
        peak = coordinate(rows[0]["before_eef"][arm]["position"], arm, frames)
        low, loading = peak, []
        for row in rows:
            z = coordinate(row["after_eef"][arm]["position"], arm, frames)
            if loading and z - low >= MEASURED_PHASE_DEADBAND_M:
                # Visible actuation may precede the deepest own-tool pose.
                # Retreat is measured from that stroke's low, not from the
                # earlier effect-frame height. No contact/effect is inferred.
                result[arm].update(loading)
                peak, low, loading = z, z, []
            elif peak - z >= MEASURED_PHASE_DEADBAND_M:
                loading.append(row["after_step_id"])
                low = min(low, z)
            else:
                peak = max(peak, z)
                low = z
    return result
