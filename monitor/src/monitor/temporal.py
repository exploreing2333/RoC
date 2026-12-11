from __future__ import annotations
from typing import Sequence, List
import numpy as np

TASKSTART1_TRANSITION4_SUBTASK3_SUPERVISION_SLOTS = (5, 6, 7)


def taskstart1_transition4_subtask3_layout(
    query_frame_idx: int,
    current_subtask_start_frame: int,
    transition_history_frames: Sequence[int] | None = None,
    *,
    preserve_fixed_first_with_masked_padding: bool = False,
) -> tuple[List[int], List[bool], List[bool]]:
    """Build the fixed V62 visual-memory layout without visible padding.

    Slot 1 is the episode's first observation. Slots 2--5 are a right-aligned
    FIFO containing at most four historical frames.
    Slots 6--8 uniformly cover the runtime current-subtask interval. Repeated
    indices needed to preserve the fixed eight-slot tensor are masked, keeping
    only their latest occurrence; the current observation is therefore always
    visible and always owns the final progress target.
    """
    query = int(query_frame_idx)
    start = int(current_subtask_start_frame)
    if query < 0 or start < 0 or start > query:
        raise ValueError(
            "V62 layout requires 0 <= current_subtask_start_frame <= query"
        )
    history = [int(value) for value in (transition_history_frames or [])]
    if any(value < 0 or value > query for value in history):
        raise ValueError("Transition-memory frames must be causal")
    if history != sorted(history):
        raise ValueError("Transition-memory frames must be chronological")
    history = history[-4:]
    missing = 4 - len(history)
    indices = [0] + [0] * missing + history
    local = np.rint(np.linspace(start, query, 3)).astype(np.int64).tolist()
    local[0] = start
    local[-1] = query
    indices.extend(int(value) for value in local)

    nominal_valid = [True] + [False] * missing + [True] * len(history) + [True] * 3
    # A fixed/global, transition, or local placeholder may refer to the same
    # physical frame. Only the latest semantic occurrence remains visible.
    if preserve_fixed_first_with_masked_padding:
        # Missing FIFO slots are inert padding, not semantic occurrences of
        # frame zero. Ignore them while resolving real-frame collisions so
        # the permanent first observation remains visible in the new layout.
        frame_valid = [
            bool(
                valid
                and not any(
                    later_valid and later_index == index
                    for later_index, later_valid in zip(
                        indices[position + 1 :],
                        nominal_valid[position + 1 :],
                    )
                )
            )
            for position, (index, valid) in enumerate(zip(indices, nominal_valid))
        ]
    else:
        # Preserve the exact V62/V65 masking contract for old checkpoints.
        frame_valid = [
            bool(valid and index not in indices[position + 1 :])
            for position, (index, valid) in enumerate(zip(indices, nominal_valid))
        ]
    progress_valid = frame_valid[5:8]
    if len(indices) != 8 or len(frame_valid) != 8 or len(progress_valid) != 3:
        raise AssertionError("V62 layout must remain fixed at 5+3 slots")
    if indices[-1] != query or not frame_valid[-1] or not progress_valid[-1]:
        raise AssertionError("The current observation must remain visible")
    return indices, frame_valid, progress_valid
