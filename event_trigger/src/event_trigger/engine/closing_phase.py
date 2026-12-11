"""Closing-cycle cues from observed opening commands and a pending qpos14 chunk.

An observation is the last commanded gripper opening, not finger gap or contact
truth. Only ``update_observed`` advances history; ``scan`` reads candidate
commands without promoting them to observations. No scene evidence is used.
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from operator import index
from typing import Any

import numpy as np

CLOSING_DROP_THRESHOLD = 0.02
CLOSING_COMPARISON_TOLERANCE = float(np.finfo(np.float32).eps)
MAX_SCAN_ACTIONS = 32


@dataclass(frozen=True)
class _ArmPhase:
    opening: float
    peak: float
    trough: float
    beginning: bool


@dataclass(frozen=True)
class ClosingPhaseState:
    """Immutable per-arm command history for one owner/goal identity.

    ``beginning`` retains a peak only until an observed .02 closing onset.
    Afterwards the trough tracks cumulative reopening; a .02 reopening rearms
    onset accumulation even below .5. Continued narrowing can still produce
    a fresh meaningful drop within a candidate chunk.
    """

    context: Hashable
    arms: tuple[_ArmPhase, _ArmPhase]
    physical_step: int | None


def _opening(value: float) -> float:
    opening = float(value)
    if not isfinite(opening):
        raise ValueError("Gripper opening commands must be finite")
    return min(1.0, max(0.0, opening))


def _meaningful(drop: float) -> bool:
    return drop >= CLOSING_DROP_THRESHOLD - CLOSING_COMPARISON_TOLERANCE


def _advance(phase: _ArmPhase, opening: float) -> _ArmPhase:
    if phase.beginning:
        peak = max(phase.peak, opening)
        if not _meaningful(peak - opening):
            return _ArmPhase(opening, peak, min(phase.trough, opening), True)
        # The onset is already observed. Retire its peak before scanning any
        # pending command so an old wide opening cannot turn jitter into a cue.
        return _ArmPhase(opening, opening, opening, False)

    trough = min(phase.trough, opening)
    if _meaningful(opening - trough):
        return _ArmPhase(opening, opening, opening, True)
    return _ArmPhase(opening, opening, trough, False)


def update_observed(
    state: ClosingPhaseState | None,
    current_openings: Sequence[float],
    context: Hashable,
    *,
    physical_step: int | None = None,
) -> ClosingPhaseState:
    """Return new history from the last actually observed left/right commands.

    Pass ``None`` initially and an immutable owner/goal identity as ``context``;
    the session's ``(owner_epoch, instance_id, committed_idx, current_subtask)``
    tuple is suitable. Any identity change resets both arms from these current
    commands, regardless of the prior step or phase.

    Optional ``physical_step`` is the actual ACK/observation counter. In one
    context, a repeated counter is ignored and a decreasing counter is rejected.
    Without it, each call accepts the supplied commands, and rereading unchanged
    commands is idempotent. Update after actual commands, including approved
    execution, so history does not miss a consumed onset or a reopening.
    """
    openings = tuple(_opening(value) for value in current_openings)
    if len(openings) != 2:
        raise ValueError("current_openings must contain left and right commands")
    if physical_step is not None:
        physical_step = index(physical_step)
        if physical_step < 0:
            raise ValueError("physical_step must be nonnegative")

    if state is None or state.context != context:
        arms = tuple(_ArmPhase(value, value, value, True) for value in openings)
    else:
        if physical_step is not None and state.physical_step is not None:
            if physical_step < state.physical_step:
                raise ValueError("physical_step cannot decrease within a context")
            if physical_step == state.physical_step:
                return state
        arms = tuple(
            _advance(phase, value) for phase, value in zip(state.arms, openings)
        )
    return ClosingPhaseState(context, arms, physical_step)


def scan(
    state: ClosingPhaseState,
    pending_actions: Iterable[Sequence[float]],
    chunk_serial: int,
    approved_keys: Collection[tuple[int, str, str]] = (),
) -> list[dict[str, Any]]:
    """Return the first unapproved meaningful closing trend for each arm.

    Read at most32 qpos14 commands (opening indices6 and13); the caller must
    additionally truncate to the remaining native horizon. Onset accumulation
    combines unconsumed observed small drops with a new candidate decrease.
    After an observed onset, the candidate must supply its own .02 drop. An
    earlier candidate opening may establish that scan's peak in either phase.
    A flat/opening command never triggers: the cue row must decrease by >1e-9.

    Keys and evidence fields match ``HybridDirectSession._operation_event``.
    Only the supplied exact chunk/arm/closing_trend keys suppress rows. Scanning
    is pure; even an approved cue or a future opening cannot change history.
    """
    actions = tuple(islice(pending_actions, MAX_SCAN_ACTIONS))
    trends = []
    for phase, arm, command_index in zip(state.arms, ("left", "right"), (6, 13)):
        key = (chunk_serial, arm, "closing_trend")
        if key in approved_keys:
            continue
        peak = phase.peak if phase.beginning else phase.opening
        previous = phase.opening
        for offset, action in enumerate(actions):
            opening = _opening(action[command_index])
            peak = max(peak, opening)
            if opening < previous - 1e-9 and _meaningful(peak - opening):
                trends.append(
                    dict(
                        arm=arm,
                        action_offset=offset,
                        command_peak=peak,
                        command_after=opening,
                        cumulative_drop=peak - opening,
                        key=list(key),
                    )
                )
                break
            previous = opening
    return trends


def closing_phase_evidence(closure, actions, current_grippers):
    """Find jaw-motion onset only inside a proposal with a closing edge.

    A small open-command fluctuation by itself never arms this event. The
    existing semantic crossing anchors an actual planned closing phase;
    its first cumulative 2% reduction from the running opening peak is the
    earlier review reference. This uses robot commands, not object contact.
    """
    index = 0 if closure["arm"] == "left" else 1
    crossing = int(closure["action_offset"])
    peak = float(current_grippers[index])
    onset = crossing
    before = peak
    after = peak
    for offset, action in enumerate(actions[: crossing + 1]):
        opening = float(action[6 if index == 0 else 13])
        before = (
            float(current_grippers[index])
            if offset == 0
            else float(actions[offset - 1][6 if index == 0 else 13])
        )
        after = opening
        peak = max(peak, opening)
        if peak - opening >= 0.02 - 1e-09:
            (onset, after) = (offset, opening)
            break
    return dict(
        closure,
        semantic_crossing_action_offset=crossing,
        narrowing_action_offset=onset,
        narrowing_command_before=before,
        narrowing_command_after=after,
        narrowing_delta=0.02,
    )
