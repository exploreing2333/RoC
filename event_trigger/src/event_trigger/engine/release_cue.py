"""Opening intent for visually acquired hands; never contact or outcome truth."""

from .closing_phase import CLOSING_COMPARISON_TOLERANCE


def release_cues(actions, openings, acquired_arms, chunk_serial):
    """Scan the valid candidate for opening onset before a planned open range.

    Closed-range regulation and empty-hand openings are excluded. The .5
    command boundary identifies a planned opening phase, not physical release.
    Candidate scans are pure; only actual ACKs can update observed motion.
    """
    result = []
    for arm, index, current in zip(("left", "right"), (6, 13), openings):
        if arm not in acquired_arms or float(current) >= 0.5:
            continue
        values = [min(1.0, max(0.0, float(a[index]))) for a in actions]
        crossing = next((i for i, value in enumerate(values) if value >= 0.5), None)
        if crossing is None:
            continue
        trough = previous = float(current)
        onset = crossing
        for offset, value in enumerate(values[: crossing + 1]):
            trough = min(trough, value)
            if (
                value > previous
                and value - trough >= 0.02 - CLOSING_COMPARISON_TOLERANCE
            ):
                onset = offset
                break
            previous = value
        result.append(
            dict(
                arm=arm,
                action_offset=onset,
                opening_crossing_offset=crossing,
                key=[chunk_serial, arm, "release_opening"],
            )
        )
    return result
