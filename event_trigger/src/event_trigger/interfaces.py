"""Stateful component protocols for action, progress and native execution."""

from typing import Any, Protocol

SYSTEM0_METHODS = (
    "reset",
    "step",
    "finish_episode",
    "_record_observation",
    "_collect_completed_progress",
    "_submit_progress",
    "_condition_for_replan",
    "enable_transactional_subtask_commit",
    "pending_subtask_transition",
    "commit_pending_subtask_transition",
)
SYSTEM0_STATE = (
    "pending_actions",
    "step_count",
    "inference_count",
    "action_ensembler",
    "_action_committed_idx",
    "_ensemble_committed_idx",
    "_deferred_progress_committed_idx",
    "_latched_progress_condition",
    "_latched_progress_env_step",
    "_latched_progress_from_idx",
    "_latest_progress_condition",
    "_progress_futures",
    "_progress_gate_limits",
    "_episode_action_records",
    "_episode_progress_records",
    "_task_env",
    "_timing",
    "action_control_type",
    "progress_stride",
)
SYSTEM05_METHODS = (
    "reset",
    "close",
    "enable_transactional_system05",
    "commit_pending_transition",
    "enable_etg_language_gate",
    "repair_semantic_state",
    "sync_gpt_memory",
    "propose_after_gpt_completion",
)


class System0(Protocol):
    pending_actions: Any
    conditioner: Any
    step_count: int
    inference_count: int

    def reset(self) -> None: ...
    def step(self, task, observation) -> None: ...
    def finish_episode(self) -> None: ...
    def _record_observation(self, observation) -> None: ...
    def _collect_completed_progress(self) -> bool: ...
    def _submit_progress(self, instruction: str, *, is_replan: bool) -> Any: ...
    def _condition_for_replan(self, *, progress_due: bool) -> Any: ...


class System05(Protocol):
    pending_transition: dict | None

    def reset(self, batch_size: int = 1) -> None: ...
    def close(self) -> None: ...
    def enable_transactional_system05(self) -> None: ...
    def enable_etg_language_gate(self) -> dict: ...
    def sync_gpt_memory(self, **patch) -> dict: ...
    def repair_semantic_state(self, *, instruction, source_task_name, patch) -> Any: ...
    def propose_after_gpt_completion(
        self, *, instruction, completed_subtasks, memory_version, source_task_name
    ) -> dict: ...


class Environment(Protocol):
    task: Any
    controller: Any
    last_obs: dict

    def setup(self) -> None: ...
    def observation(self) -> dict: ...
    def close(self) -> None: ...


def check_system0(value):
    missing = [n for n in SYSTEM0_METHODS if not callable(getattr(value, n, None))]
    missing += [n for n in SYSTEM0_STATE if not hasattr(value, n)]
    if missing:
        raise TypeError("Incomplete system0 runtime interface: " + ", ".join(missing))
    if not callable(getattr(value.pending_actions, "appendleft", None)):
        raise TypeError("system0 pending_actions must be a mutable deque")


def check_system05(value):
    missing = [n for n in SYSTEM05_METHODS if not callable(getattr(value, n, None))]
    if not hasattr(value, "pending_transition"):
        missing.append("pending_transition")
    if missing:
        raise TypeError("Incomplete system0.5 runtime interface: " + ", ".join(missing))
