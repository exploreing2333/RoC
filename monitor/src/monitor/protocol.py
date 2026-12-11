from __future__ import annotations
from dataclasses import dataclass
import torch


@dataclass
class MonitorCondition:
    memory_tokens: torch.Tensor
    memory_mask: torch.BoolTensor
    current_progress_tokens: torch.Tensor
    current_progress_mask: torch.BoolTensor
    subtask_tokens: torch.Tensor
    subtask_layer_tokens: torch.Tensor | None
    subtask_mask: torch.BoolTensor
    instruction_tokens: torch.Tensor
    instruction_mask: torch.BoolTensor
    subtask_token_ids: torch.LongTensor
    sequences: torch.LongTensor
    decoded_active_idx: int
    planner_active_idx: int
    planner_plan_frozen: bool
    planner_committed_idx: int
    current_subtask: str
    plan: tuple[str, ...]
    execution_history: tuple[str, ...]
    generated_text: str
    parse_valid: bool
    parse_error: str
    planner_repair: str
    accepted_incomplete_plan: bool
    planner_update_applied: bool
    planner_committed_now: bool
    local_progress: float
    global_progress: float
    progress_bin: int
    progress_confidence: float
    progress_logits: torch.Tensor
    done_probability: float
    language_invoked: bool
    state_event: str
