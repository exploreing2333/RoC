#!/usr/bin/env python3
"""
Dataclasses for RBM model dataset trajectory structures.
Defines the standard format for HuggingFace dataset trajectories.
"""

from typing import Any, Union, List, Dict, Tuple, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import torch


class Trajectory(BaseModel):
    """Trajectory structure containing frames, metadata, and progress information."""

    # Core trajectory fields
    frames: Union[List[str], np.ndarray, None] = None
    frames_shape: Optional[Tuple] = None
    # Optional frame-aligned episode proprioception. State-aware SubtaskRBM
    # samples require one 14-D row for every real causal image, in the same
    # presentation order (including reverse/rewind augmentation).
    robot_states: Union[torch.Tensor, np.ndarray, None] = None
    robot_state_schema: Optional[str] = None

    # If embeddings are precomputed
    embeddings_path: Optional[str] = None
    video_embeddings: Union[torch.Tensor, np.ndarray, None] = None
    text_embedding: Union[torch.Tensor, np.ndarray, None] = None

    id: Optional[str] = None
    task: Optional[str] = None
    lang_vector: Union[np.ndarray, List[float], None] = None
    data_source: Optional[str] = None
    quality_label: Optional[str] = None
    is_robot: Optional[bool] = None

    # Progress and metadata
    # Can be List[float] for continuous progress, np.ndarray, or List[np.ndarray] for C51 discrete distributions
    target_progress: Optional[
        Union[List[float], List[torch.Tensor], torch.Tensor, None]
    ] = None
    partial_success: Optional[Union[float, torch.Tensor]] = (
        None  # float for continuous, Tensor for C51 discrete
    )
    success_label: Optional[List[float]] = (
        None  # Success labels for each frame (1.0 for success, 0.0 for failure)
    )
    predict_last_frame_mask: Optional[List[float]] = (
        None  # Mask for partial_success: 1.0 for last frame if partial_success < 1.0, otherwise all 1.0s
    )
    metadata: Optional[Dict[str, Any]] = None
    data_gen_strategy: Optional[str] = None

    # Optional semantic-segmentation metadata used by the episode subtask model.
    # These are deliberately kept on the trajectory rather than hidden in
    # metadata so label construction is inspectable and testable.
    frame_indices: Optional[List[int]] = None
    subtask_starts: Optional[List[int]] = None
    subtask_ends: Optional[List[int]] = None
    num_subtasks: Optional[int] = None
    # Per-frame annotation ordinal used only to compose/evaluate global
    # progress from the visually predicted local-subtask progress.
    progress_subtask_indices: Optional[List[int]] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ProgressSample(BaseModel):
    """Sample structure for progress evaluation."""

    trajectory: Trajectory
    sample_type: str = "progress"
    data_gen_strategy: Optional[str] = None
    resample_attempts: int = 1

    # Planner supervision.  These are optional so legacy Monitor progress
    # samples continue to deserialize unchanged.
    completed_subtasks: List[str] = Field(default_factory=list)
    active_subtask: Optional[str] = None
    target_done: Optional[bool] = None
    target_action: Optional[str] = None
    target_instruction: Optional[str] = None
    # V57 Cortex-style delta memory.  A null value means the externally
    # maintained append-only memory remains unchanged; ADVANCE rows emit only
    # the just-completed subtask instead of copying the complete history.
    target_memory_update: Optional[str] = None
    causal_language_schema: str = "subtask"
    # LingBot-style policy-conditioning context.  These fields are populated
    # only from an audited segment annotation cache; compact legacy protocols
    # remain byte-for-byte unchanged when they are absent.
    target_generation_instruction: Optional[str] = None
    target_local_scene_description: Optional[str] = None
    target_subtask_idx: Optional[int] = None
    # Event-driven planners supervise language only when a new instruction is
    # actually required: initialization or completion of the current subtask.
    # Continue/action-mode rows still supervise progress and done, but do not
    # receive an easy current-subtask echo loss.
    language_supervision: bool = True
    plan_subtasks: List[str] = Field(default_factory=list)
    # The complete annotation plan remains the output target.  The prompt may
    # contain an empty, complete, or causally truncated draft so the model
    # learns both initialization and repair without changing target grammar.
    prompt_plan_subtasks: List[str] = Field(default_factory=list)
    # Bounded canonical planner memory, serialized as exactly
    # ``current_idx=N`` and ``frontier_idx=M`` for the absolute protocol. The
    # legacy field name is retained so older scripts can read new samples.
    execution_history: List[str] = Field(default_factory=list)
    query_frame_idx: Optional[int] = None
    active_subtask_idx: Optional[int] = None
    planner_transition_armed: Optional[bool] = None
    planner_dwell_frames: Optional[int] = None
    planner_keep_streak: Optional[int] = None
    planner_min_dwell_frames: Optional[int] = None
    planner_rearm_keep_frames: Optional[int] = None
    planner_last_transition_action: Optional[str] = None
    planner_last_consumed_boundary_idx: Optional[int] = None
    planner_last_consumed_boundary_action: Optional[str] = None
    planner_transition_epoch: int = 0
    # Four consecutive dataset indices form one event/state-machine bundle.
    # The trainer aggregates their action probabilities into an event loss.
    event_group_id: int = -1
    event_target_action: Optional[str] = None
    event_supervision_weight: float = 1.0
    boundary_offset: Optional[int] = None
    sequence_position: int = 0
    planner_plan_source: str = "annotation"
    sample_role: Optional[str] = None
    planner_bootstrap: bool = False
    # ``absolute_ordinal`` uses one target grammar at every time:
    # active_idx + current instruction + complete plan.  At deployment the
    # plan suffix may be skipped after the current instruction; the
    # autoregressive prefix is unchanged. ``action`` keeps old checkpoints and
    # tests readable.
    planner_protocol: str = "action"
    planner_plan_frozen: bool = True
    # New forward-only long-memory runs never expose rollback as a legal
    # deployment action. TASK_DONE is deterministically ADVANCE at the final
    # cached-plan ordinal, so no redundant language head is required.
    planner_forward_only: bool = False


class PreferenceSample(BaseModel):
    """Sample structure for preference prediction: chosen vs rejected where chosen is preferred."""

    # Trajectories
    chosen_trajectory: Trajectory
    rejected_trajectory: Trajectory

    sample_type: str = "preference"
    data_gen_strategy: Optional[str] = None
    resample_attempts: int = 1


SampleType = Union[PreferenceSample, ProgressSample]
