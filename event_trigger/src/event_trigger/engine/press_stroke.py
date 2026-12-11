"""Locate actual loading strokes and the first pending ascent from robot ACKs.

Motion identifies a review boundary, never target actuation or correction depth.
"""

import math
from .interaction_geometry import coordinate, directions
from .press_intent import MEASURED_PHASE_DEADBAND_M

MIN_DESCENT_M = 0.002
REARM_RISE_M = MEASURED_PHASE_DEADBAND_M


def active_stroke(records, entry_ack, current_ack, arm, frames=None):
    """Reconstruct a descent occurrence across chunks from actual ACKs only.

    A resolved actual rise ends the descent run. A subsequent run still needs
    2 mm of actual descent; plateau jitter cannot create another stroke.
    The phase deadband is not the independent full-unload/actuation threshold.
    Missing ACKs invalidate continuity rather than joining separate strokes.
    """
    rows = [r for r in records if entry_ack < r["after_step_id"] <= current_ack]
    if not rows:
        return None
    first = rows[0]
    peak_ack = first["before_step_id"]
    peak_z = coordinate(first["before_eef"][arm]["position"], arm, frames)
    low_ack, low_z = peak_ack, peak_z
    descending = False
    previous = peak_ack
    for row in rows:
        if row["before_step_id"] != previous:
            return None
        previous = row["after_step_id"]
        z = coordinate(row["after_eef"][arm]["position"], arm, frames)
        if not math.isfinite(z):
            return None
        if not descending:
            if z >= peak_z:
                peak_ack, peak_z = previous, z
                low_ack, low_z = previous, z
            elif peak_z - z >= MIN_DESCENT_M:
                descending = True
                low_ack, low_z = previous, z
        elif z < low_z:
            low_ack, low_z = previous, z
        elif z - low_z >= REARM_RISE_M:
            descending = False
            peak_ack = low_ack = previous
            peak_z = low_z = z
    if previous != current_ack or not descending:
        return None
    return dict(
        arm=arm,
        start_ack=peak_ack,
        low_ack=low_ack,
        low_z=low_z,
        excursion_m=peak_z - low_z,
    )


def due(session, arms=None):
    frames = directions(session)
    from .press_routine import enabled

    if not enabled(session) or session.owner != "system0":
        return []
    arms = session._press_arms() if arms is None else set(arms)
    ack = int(session.task.take_action_cnt)
    pending = list(session.model.pending_actions)[
        : min(32, max(0, int(session.task.step_lim) - ack))
    ]
    if not arms or not pending or ack >= int(session.task.step_lim):
        return []
    profile = session._press_profile
    measured = session._eef_summary()
    result = []
    for arm in sorted(arms):
        stroke = active_stroke(
            session._experience, profile.get("entry_step_id", ack), ack, arm, frames
        )
        if not stroke:
            continue
        z = coordinate(measured[arm]["position"], arm, frames)
        # Once actual retreat is observable, never chase it with another press.
        if z - stroke["low_z"] > MEASURED_PHASE_DEADBAND_M:
            continue
        offset = 0 if arm == "left" else 7
        previous_action = session._experience[-1].get("executed_action")
        if previous_action is None or len(previous_action) != 14:
            continue

        def command_z(action):
            transform = (
                session.native.root_transform
                @ session.native.fks[arm].matrix(action[offset : offset + 6])
                @ session.native.offsets[arm]
            )
            return coordinate(transform[:3, 3], arm, frames)

        previous_z = command_z(previous_action)
        command_heights = [command_z(a) for a in pending[:3]]
        next_z = command_heights[0]
        # Compare command FK with command FK. Tracking residuals between the
        # last command and measured pose must not hide an intended ascent.
        # A tiny first rise can use the same next three valid commands to
        # resolve the trend, but an immediate further descent is never skipped.
        if (
            not all(math.isfinite(v) for v in [previous_z, *command_heights])
            # A numerical plateau is not an ascent. Wait for its actual
            # next positive command, still before executing that command.
            or next_z - previous_z <= 1e-6
            or max(command_heights) - previous_z < MEASURED_PHASE_DEADBAND_M
        ):
            continue
        result.append(
            dict(
                stroke,
                at_ack=ack,
                next_command_delta_z_m=next_z - previous_z,
                next_command_delta_from_measured_z_m=next_z - z,
            )
        )
    return result
