"""Structured linear-plan state and legal KEEP/ADVANCE/ROLLBACK transitions."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


KEEP = "keep"
ADVANCE = "advance"
ROLLBACK = "rollback"
PLANNER_ACTIONS = (KEEP, ADVANCE, ROLLBACK)
TASK_COMPLETE = "TASK_COMPLETE"

_PLAN_LINE = re.compile(r"^\[(\d+)\]\s+(.+?)\s*$")
_ABSOLUTE_PREFIX = re.compile(
    r"^active_idx=(\d+)<\|instruction_token\|>(.*)$",
    re.DOTALL,
)
_CURRENT_AND_PLAN = re.compile(
    r"^(.*?)<\|plan_token\|>(.*)$",
    re.DOTALL,
)
_CANONICAL_CURRENT = re.compile(r"^current_idx=(\d+)$")
_CANONICAL_FRONTIER = re.compile(r"^frontier_idx=(\d+)$")
_NEXT_SUBTASK_OUTPUT = re.compile(
    r"^(keep|advance)<\|instruction_token\|>(.+?)\s*$",
    re.DOTALL,
)


def normalize_instruction(text: str) -> str:
    return " ".join(text.casefold().split())


def format_plan(plan: Iterable[str]) -> str:
    items = [str(item).strip() for item in plan]
    if not items or any(not item for item in items):
        raise ValueError("Planner plan must contain non-empty instructions")
    return "\n".join(f"[{idx}] {instruction}" for idx, instruction in enumerate(items))


def format_canonical_ordinal_memory(
    current_idx: int,
    frontier_idx: int,
) -> list[str]:
    """Serialize the complete bounded planner memory in one fixed schema."""
    current_idx = int(current_idx)
    frontier_idx = int(frontier_idx)
    if current_idx < 0:
        raise ValueError("current_idx must be non-negative")
    if frontier_idx < current_idx:
        raise ValueError("frontier_idx must be at least current_idx")
    return [
        f"current_idx={current_idx}",
        f"frontier_idx={frontier_idx}",
    ]


def parse_canonical_ordinal_memory(lines: Iterable[str]) -> tuple[int, int]:
    """Parse only the fixed two-line memory format used in train and rollout."""
    items = [str(item).strip() for item in lines]
    if len(items) != 2:
        raise ValueError("Canonical ordinal memory must contain exactly two lines")
    current_match = _CANONICAL_CURRENT.fullmatch(items[0])
    frontier_match = _CANONICAL_FRONTIER.fullmatch(items[1])
    if current_match is None or frontier_match is None:
        raise ValueError(
            "Canonical ordinal memory must be current_idx=N then frontier_idx=M"
        )
    current_idx = int(current_match.group(1))
    frontier_idx = int(frontier_match.group(1))
    if frontier_idx < current_idx:
        raise ValueError("frontier_idx must be at least current_idx")
    return current_idx, frontier_idx


def parse_plan(text: str) -> list[str]:
    """Parse the bootstrap plan and require contiguous, unique ordinals."""
    plan: list[str] = []
    for raw_line in text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _PLAN_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"Malformed planner line: {raw_line!r}")
        ordinal = int(match.group(1))
        if ordinal != len(plan):
            raise ValueError(
                f"Planner ordinals must be contiguous from zero; expected {len(plan)}, got {ordinal}"
            )
        instruction = match.group(2).strip()
        if normalize_instruction(instruction) == normalize_instruction(TASK_COMPLETE):
            raise ValueError(
                "Bootstrap plan must not include TASK_COMPLETE as an executable subtask"
            )
        plan.append(instruction)
    if not plan:
        raise ValueError("Bootstrap generation produced an empty plan")
    return plan


def format_candidate(ordinal: int, instruction: str) -> str:
    if ordinal < 0 or not instruction.strip():
        raise ValueError(
            "Candidate requires a non-negative ordinal and non-empty instruction"
        )
    return f"[{ordinal}] {instruction.strip()}"


def parse_candidate(text: str) -> tuple[int, str]:
    match = _PLAN_LINE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"Malformed planner candidate: {text!r}")
    return int(match.group(1)), match.group(2).strip()


@dataclass(frozen=True)
class NextSubtaskPrediction:
    """One plan-free high-level planner prediction."""

    action: str
    instruction: str


def parse_next_subtask_prediction(text: str) -> NextSubtaskPrediction:
    """Parse exactly ``KEEP/current`` or ``ADVANCE/next`` output grammar."""
    normalized = text.replace("<|im_end|>", "").strip()
    match = _NEXT_SUBTASK_OUTPUT.fullmatch(normalized)
    if match is None:
        raise ValueError(f"Malformed next-subtask output: {text!r}")
    action, instruction = match.groups()
    instruction = instruction.strip()
    if not instruction or "<|" in instruction or "[0]" in instruction:
        raise ValueError(
            "Next-subtask output must contain exactly one plain instruction"
        )
    if (
        normalize_instruction(instruction) == normalize_instruction(TASK_COMPLETE)
        and action != ADVANCE
    ):
        raise ValueError("TASK_COMPLETE is valid only with ADVANCE")
    return NextSubtaskPrediction(action=action, instruction=instruction)


@dataclass(frozen=True)
class NextSubtaskTransition:
    """Result of applying a prediction to plan-free runtime memory."""

    action: str
    instruction: str
    previous_instruction: str | None
    applied: bool
    reason: str
    task_complete: bool


@dataclass
class NextSubtaskState:
    """Minimal runtime memory: completed history plus one current subtask."""

    current_subtask: str | None = None
    completed_subtasks: list[str] | None = None
    task_complete: bool = False

    def __post_init__(self) -> None:
        if self.completed_subtasks is None:
            self.completed_subtasks = []
        if self.task_complete and self.current_subtask is not None:
            raise ValueError("Completed task cannot retain a current subtask")

    def apply(self, prediction: NextSubtaskPrediction) -> NextSubtaskTransition:
        """Apply one prediction without plan lookup, ordinal, or refresh gate."""
        previous = self.current_subtask
        if self.task_complete:
            return NextSubtaskTransition(
                prediction.action,
                prediction.instruction,
                previous,
                False,
                "already_complete",
                True,
            )
        if previous is None:
            if prediction.action != KEEP or normalize_instruction(
                prediction.instruction
            ) == normalize_instruction(TASK_COMPLETE):
                return NextSubtaskTransition(
                    prediction.action,
                    prediction.instruction,
                    previous,
                    False,
                    "initialization_requires_keep_subtask",
                    False,
                )
            self.current_subtask = prediction.instruction
            return NextSubtaskTransition(
                prediction.action,
                prediction.instruction,
                previous,
                True,
                "initialized",
                False,
            )
        if prediction.action == KEEP:
            if normalize_instruction(prediction.instruction) != normalize_instruction(
                previous
            ):
                return NextSubtaskTransition(
                    prediction.action,
                    prediction.instruction,
                    previous,
                    False,
                    "keep_changed_instruction",
                    False,
                )
            return NextSubtaskTransition(
                prediction.action,
                previous,
                previous,
                True,
                "kept",
                False,
            )
        if prediction.action != ADVANCE:
            return NextSubtaskTransition(
                prediction.action,
                prediction.instruction,
                previous,
                False,
                "unsupported_action",
                False,
            )

        self.completed_subtasks.append(previous)
        if normalize_instruction(prediction.instruction) == normalize_instruction(
            TASK_COMPLETE
        ):
            self.current_subtask = None
            self.task_complete = True
            reason = "task_completed"
        else:
            # Repeated adjacent language is legal in episode (for example,
            # pressing the same button multiple times), so never deduplicate.
            self.current_subtask = prediction.instruction
            reason = "advanced"
        return NextSubtaskTransition(
            prediction.action,
            prediction.instruction,
            previous,
            True,
            reason,
            self.task_complete,
        )


@dataclass(frozen=True)
class AbsoluteOrdinalPrediction:
    """One parsed output from the low-rule absolute-ordinal protocol."""

    active_idx: int
    instruction: str
    plan: list[str] | None


def parse_absolute_ordinal_prediction(
    text: str,
    *,
    frozen_plan: list[str] | None,
) -> AbsoluteOrdinalPrediction:
    """Parse exactly the same target grammar used by the training collator.

    Full outputs always contain the current line followed by a complete plan.
    A deployed fast-path output may stop immediately before the plan body,
    after emitting ``<|plan_token|>``; that prefix is valid only when a cached
    plan exists. No previous ordinal or transition action participates in
    validation.
    """
    normalized = text.replace("<|im_end|>", "").strip()
    match = _ABSOLUTE_PREFIX.fullmatch(normalized)
    if match is None:
        raise ValueError(f"Malformed absolute-ordinal output: {text!r}")
    active_idx = int(match.group(1))
    payload = match.group(2).strip()
    plan_match = _CURRENT_AND_PLAN.fullmatch(payload)
    if plan_match is None:
        raise ValueError("Absolute output is missing the plan marker")
    current_payload = plan_match.group(1).strip()
    plan_payload = plan_match.group(2).strip()
    candidate_idx, instruction = parse_candidate(current_payload)
    if candidate_idx != active_idx:
        raise ValueError("Payload ordinal does not match active_idx")
    if plan_payload:
        plan = parse_plan(plan_payload)
    elif frozen_plan is not None:
        plan = None
    else:
        raise ValueError("Plan initialization requires a complete plan body")

    reference_plan = (
        [str(item).strip() for item in frozen_plan] if plan is None else plan
    )
    if not reference_plan or any(not item for item in reference_plan):
        raise ValueError("Reference plan must contain non-empty instructions")
    if not 0 <= active_idx <= len(reference_plan):
        raise ValueError("Generated active_idx is outside the reference plan")
    expected = (
        TASK_COMPLETE
        if active_idx == len(reference_plan)
        else reference_plan[active_idx]
    )
    if normalize_instruction(instruction) != normalize_instruction(expected):
        raise ValueError("Generated current instruction does not match its plan line")
    return AbsoluteOrdinalPrediction(active_idx, expected, plan)


@dataclass
class AbsoluteOrdinalState:
    """Runtime plan plus bounded canonical ordinal memory.

    Initial plan construction may use multiple observations. Later ordinal
    changes use ``transition_confirm_observations`` and, once committed,
    overwrite ``current_idx`` while monotonically updating ``frontier_idx``.
    No natural-language event log is accumulated or fed back to the model.
    """

    candidate_plan: list[str] | None = None
    frozen_plan: list[str] | None = None
    active_idx: int | None = None
    committed_active_idx: int | None = None
    pending_active_idx: int | None = None
    pending_count: int = 0
    pending_plan: list[str] | None = None
    frontier_idx: int | None = None
    memory_format: str = "canonical"
    execution_history: list[str] | None = None
    rollback_recovery_targets: list[int] | None = None
    executed_plan_prefix_length: int = 0
    initialization_observations: int = 0
    confirm_observations: int = 2
    transition_confirm_observations: int = 2
    candidate_update_count: int = 0
    candidate_rejection_count: int = 0
    last_candidate_update_reason: str | None = None
    last_raw_plan: list[str] | None = None

    @property
    def plan_frozen(self) -> bool:
        return self.frozen_plan is not None

    @property
    def prompt_plan(self) -> list[str]:
        return list(self.frozen_plan or [])

    @property
    def prompt_history(self) -> list[str]:
        if self.committed_active_idx is None:
            return []
        if self.memory_format == "execution_events":
            return list(self.execution_history or [])
        if self.memory_format != "canonical":
            raise ValueError(f"Unknown ordinal memory format: {self.memory_format!r}")
        frontier_idx = (
            int(self.committed_active_idx)
            if self.frontier_idx is None
            else int(self.frontier_idx)
        )
        return format_canonical_ordinal_memory(
            int(self.committed_active_idx),
            frontier_idx,
        )

    def _append_transition_history(self, before_idx: int, after_idx: int) -> None:
        """Maintain the legacy prompt format for old checkpoints only."""
        if self.execution_history is None:
            self.execution_history = []
        event_idx = len(self.execution_history)
        plan = self.frozen_plan or []
        if after_idx < before_idx:
            if self.rollback_recovery_targets is None:
                self.rollback_recovery_targets = []
            self.rollback_recovery_targets.append(before_idx)
            self.execution_history.append(
                f"#{event_idx} ROLLBACK s{before_idx} -> s{after_idx}"
            )
            return
        instruction = plan[before_idx] if 0 <= before_idx < len(plan) else TASK_COMPLETE
        recovery_targets = self.rollback_recovery_targets or []
        is_catchup = after_idx in recovery_targets
        if is_catchup:
            recovery_targets.remove(after_idx)
        suffix = " (catch-up)" if is_catchup else ""
        self.execution_history.append(
            f"#{event_idx} COMPLETE s{before_idx}{suffix}: {instruction}"
        )

    @property
    def requires_full_plan(self) -> bool:
        return not self.plan_frozen or self.pending_active_idx is not None

    @property
    def active_instruction(self) -> str | None:
        plan = self.frozen_plan or self.candidate_plan
        if plan is None or self.active_idx is None:
            return None
        return TASK_COMPLETE if self.active_idx == len(plan) else plan[self.active_idx]

    @staticmethod
    def _normalized_plan(plan: list[str]) -> tuple[str, ...]:
        return tuple(normalize_instruction(item) for item in plan)

    def _update_candidate_plan(self, incoming: list[str]) -> None:
        """Update the append-biased memory and record the exact decision."""
        self.last_raw_plan = list(incoming)
        if self.candidate_plan is None:
            self.candidate_plan = list(incoming)
            self.candidate_update_count += 1
            self.last_candidate_update_reason = "initialized"
            return

        current = list(self.candidate_plan)
        current_normalized = self._normalized_plan(current)
        incoming_normalized = self._normalized_plan(incoming)
        if incoming_normalized == current_normalized:
            self.last_candidate_update_reason = "normalized_equal_no_write"
            return
        if len(incoming) < len(current):
            self.candidate_rejection_count += 1
            self.last_candidate_update_reason = "shorter_rejected_keep_longer"
            return

        # Preserve the existing surface form at ordinals that are equal after
        # normalization, and write only genuinely changed/new lines.  This is
        # a deterministic ordinal merge, not semantic deduplication.
        merged = [
            current[index]
            if index < len(current)
            and normalize_instruction(current[index])
            == normalize_instruction(incoming[index])
            else incoming[index]
            for index in range(len(incoming))
        ]
        self.candidate_plan = merged
        self.candidate_update_count += 1
        self.last_candidate_update_reason = (
            "longer_normalized_merge"
            if len(incoming) > len(current)
            else "same_length_normalized_rewrite"
        )

    def _refresh_committed_plan(
        self,
        incoming: list[str],
        *,
        before_idx: int,
        after_idx: int,
    ) -> None:
        """Preserve executed IDs and replace the entire unresolved suffix.

        A later plan is allowed to be shorter or longer than the cached plan.
        Only the prefix that execution has already made externally observable
        is immutable. Differences inside that prefix are ignored rather than
        causing the useful future suffix to be rejected.
        """
        if self.frozen_plan is None:
            raise RuntimeError("Cannot refresh an uninitialized plan")
        current = list(self.frozen_plan)
        executed_prefix = int(self.executed_plan_prefix_length)
        if after_idx > before_idx:
            # Entering ordinal N means ordinals [0, N) have completed. Preserve
            # their established IDs/text, including the subtask completed by
            # this transition.
            executed_prefix = max(executed_prefix, after_idx)
        immutable_prefix = min(executed_prefix, len(current))
        if len(incoming) < immutable_prefix:
            self.candidate_rejection_count += 1
            self.last_candidate_update_reason = (
                "refresh_missing_executed_prefix_rejected"
            )
            return
        executed_prefix_conflict = self._normalized_plan(
            incoming[:immutable_prefix]
        ) != self._normalized_plan(current[:immutable_prefix])
        merged = current[:immutable_prefix] + list(incoming[immutable_prefix:])
        self.frozen_plan = merged
        self.candidate_plan = list(merged)
        self.last_raw_plan = list(incoming)
        self.executed_plan_prefix_length = min(executed_prefix, len(merged))
        self.candidate_update_count += 1
        self.last_candidate_update_reason = (
            "refresh_future_suffix_committed_executed_prefix_preserved"
            if executed_prefix_conflict
            else "refresh_future_suffix_committed"
        )

    def update(self, prediction: AbsoluteOrdinalPrediction) -> bool:
        """Apply one raw prediction and transactionally commit persistent state."""
        committed = False
        self.active_idx = int(prediction.active_idx)
        if not self.plan_frozen:
            if prediction.plan is None:
                raise ValueError("Plan initialization requires a regenerated plan")
            self._update_candidate_plan(list(prediction.plan))
            self.initialization_observations += 1
            if self.initialization_observations >= self.confirm_observations:
                if self.candidate_plan is None:
                    raise RuntimeError("Candidate plan memory was not initialized")
                if prediction.active_idx > len(self.candidate_plan):
                    raise ValueError(
                        "Predicted active_idx is outside the accumulated candidate plan"
                    )
                self.frozen_plan = list(self.candidate_plan)
                self.committed_active_idx = int(prediction.active_idx)
                self.executed_plan_prefix_length = min(
                    int(prediction.active_idx),
                    len(self.frozen_plan),
                )
                self.frontier_idx = int(prediction.active_idx)
                self.execution_history = []
                self.rollback_recovery_targets = []
                committed = True
            return committed

        if self.committed_active_idx is None:
            raise RuntimeError("Frozen plan has no committed active ordinal")
        if prediction.active_idx == self.committed_active_idx:
            self.pending_active_idx = None
            self.pending_count = 0
            self.pending_plan = None
            self.last_candidate_update_reason = "frozen_no_write"
            return False
        if prediction.plan is None:
            raise ValueError("A candidate transition requires the full plan suffix")
        if self.pending_active_idx != prediction.active_idx:
            self.pending_active_idx = int(prediction.active_idx)
            self.pending_count = 1
            self.pending_plan = list(prediction.plan)
            self.last_candidate_update_reason = "transition_candidate_buffered"
        else:
            self.pending_count += 1
            self.pending_plan = list(prediction.plan)
        if self.pending_count < self.transition_confirm_observations:
            return False
        before_idx = int(self.committed_active_idx)
        after_idx = int(prediction.active_idx)
        if self.memory_format == "execution_events":
            self._append_transition_history(before_idx, after_idx)
        self._refresh_committed_plan(
            self.pending_plan,
            before_idx=before_idx,
            after_idx=after_idx,
        )
        self.committed_active_idx = after_idx
        self.frontier_idx = max(
            before_idx if self.frontier_idx is None else int(self.frontier_idx),
            after_idx,
        )
        self.pending_active_idx = None
        self.pending_count = 0
        self.pending_plan = None
        committed = True
        return committed

    def compose_progress(self, local_progress: float) -> float:
        plan = self.frozen_plan or self.candidate_plan
        if not plan or self.active_idx is None:
            raise ValueError(
                "A valid plan and ordinal are required for deployed progress"
            )
        bounded_local = min(1.0, max(0.0, float(local_progress)))
        if self.active_idx == len(plan):
            return 1.0
        return (self.active_idx + bounded_local) / len(plan)


@dataclass(frozen=True)
class PlannerTransition:
    action: str
    before_idx: int
    expected_idx: int
    candidate_idx: int | None
    candidate_instruction: str | None
    legal_candidate: bool
    gate_open: bool
    applied: bool
    reason: str
    after_idx: int
    terminal_after: bool


@dataclass(frozen=True)
class PlannerProgressComposition:
    """Auditable decomposition of one deployed global-progress value."""

    raw_local_progress: float
    raw_state_progress: float
    composition_ordinal: int
    composition_local_progress: float
    global_progress: float
    mode: str


def compose_deployed_global_progress(
    local_progress: float,
    transition: PlannerTransition,
    num_subtasks: int,
) -> PlannerProgressComposition:
    """Compose current-frame progress from the *applied* planner transition.

    The visual head predicts local progress in ``[0, 1]``.  A rejected
    transition must not change its ordinal.  An applied ADVANCE is anchored to
    the exact shared milestone between adjacent subtasks because its current
    image is, by definition, the completion observation for the old state.
    Applied ROLLBACK uses the committed previous ordinal and the visual local
    prediction, since the observation is already inside that previous state.
    """
    if num_subtasks < 1:
        raise ValueError("num_subtasks must be positive")
    raw_local = float(local_progress)
    bounded_local = min(1.0, max(0.0, raw_local))
    before_idx = int(transition.before_idx)
    after_idx = int(transition.after_idx)
    if not 0 <= before_idx <= num_subtasks:
        raise ValueError("transition.before_idx is outside the plan")
    if not 0 <= after_idx <= num_subtasks:
        raise ValueError("transition.after_idx is outside the plan")

    raw_state_progress = (
        1.0
        if before_idx == num_subtasks
        else (before_idx + bounded_local) / num_subtasks
    )

    if transition.applied and transition.action == ADVANCE:
        # Old-local=1 and new-local=0 are the same global milestone.  Do not
        # leak an imperfect local endpoint estimate into the deployed jump.
        composition_ordinal = after_idx
        composition_local = 0.0
        global_progress = after_idx / num_subtasks
        mode = "advance_boundary_anchor"
    elif transition.terminal_after:
        composition_ordinal = num_subtasks
        composition_local = 0.0
        global_progress = 1.0
        mode = "terminal"
    else:
        # This covers KEEP, rejected transition requests, and applied
        # ROLLBACK.  Only the latter has a different after_idx.
        composition_ordinal = min(after_idx, num_subtasks - 1)
        composition_local = bounded_local
        global_progress = (composition_ordinal + composition_local) / num_subtasks
        mode = (
            "rollback_applied_local"
            if transition.applied and transition.action == ROLLBACK
            else "state_local"
        )

    return PlannerProgressComposition(
        raw_local_progress=raw_local,
        raw_state_progress=float(raw_state_progress),
        composition_ordinal=composition_ordinal,
        composition_local_progress=float(composition_local),
        global_progress=float(min(1.0, max(0.0, global_progress))),
        mode=mode,
    )


@dataclass
class PlannerState:
    """One-dimensional plan state with an explicit transition gate."""

    plan: list[str]
    active_idx: int = 0
    transition_armed: bool = True
    keep_streak: int = 0
    dwell_frames: int = 0
    last_transition_action: str | None = None
    last_consumed_boundary_idx: int | None = None
    last_consumed_boundary_action: str | None = None
    transition_epoch: int = 0

    def __post_init__(self) -> None:
        self.plan = [str(item).strip() for item in self.plan]
        if not self.plan or any(not item for item in self.plan):
            raise ValueError("PlannerState requires a non-empty plan")
        if not 0 <= self.active_idx <= len(self.plan):
            raise ValueError("active_idx is outside the plan")
        if (
            self.last_transition_action is not None
            and self.last_transition_action not in (ADVANCE, ROLLBACK)
        ):
            raise ValueError(
                "last_transition_action must be advance, rollback, or None"
            )
        if (
            self.last_consumed_boundary_action is not None
            and self.last_consumed_boundary_action not in (ADVANCE, ROLLBACK)
        ):
            raise ValueError(
                "last_consumed_boundary_action must be advance, rollback, or None"
            )
        if self.transition_epoch < 0:
            raise ValueError("transition_epoch must be non-negative")

    @property
    def terminal(self) -> bool:
        return self.active_idx == len(self.plan)

    @property
    def active_instruction(self) -> str:
        return TASK_COMPLETE if self.terminal else self.plan[self.active_idx]

    @property
    def completed_count(self) -> int:
        return self.active_idx

    @property
    def completed_subtasks(self) -> list[str]:
        return list(self.plan[: self.active_idx])

    def expected_candidate(self, action: str) -> tuple[int, str]:
        if action == KEEP:
            return self.active_idx, self.active_instruction
        if action == ADVANCE:
            if self.terminal:
                return self.active_idx, TASK_COMPLETE
            next_idx = self.active_idx + 1
            return (
                next_idx,
                TASK_COMPLETE if next_idx == len(self.plan) else self.plan[next_idx],
            )
        if action == ROLLBACK:
            previous_idx = max(0, self.active_idx - 1)
            return previous_idx, self.plan[previous_idx]
        raise ValueError(f"Unknown planner action: {action!r}")

    def step(
        self,
        action: str,
        candidate_idx: int | None,
        candidate_instruction: str | None,
        *,
        min_dwell_frames: int,
        rearm_keep_frames: int,
    ) -> PlannerTransition:
        if action not in PLANNER_ACTIONS:
            raise ValueError(f"Unknown planner action: {action!r}")
        if min_dwell_frames < 0 or rearm_keep_frames < 1:
            raise ValueError("Invalid planner gate configuration")

        before_idx = self.active_idx
        expected_idx, expected_instruction = self.expected_candidate(action)
        legal_candidate = bool(
            candidate_idx == expected_idx
            and candidate_instruction
            and normalize_instruction(candidate_instruction)
            == normalize_instruction(expected_instruction)
        )

        if action == KEEP:
            self.dwell_frames += 1
            if not self.transition_armed:
                self.keep_streak += 1
                if self.keep_streak >= rearm_keep_frames:
                    self.transition_armed = True
            return PlannerTransition(
                action=action,
                before_idx=before_idx,
                expected_idx=expected_idx,
                candidate_idx=candidate_idx,
                candidate_instruction=candidate_instruction,
                legal_candidate=legal_candidate,
                gate_open=bool(
                    self.transition_armed and self.dwell_frames >= min_dwell_frames
                ),
                applied=False,
                reason="keep",
                after_idx=self.active_idx,
                terminal_after=self.terminal,
            )

        # Re-arming is defined by *consecutive* KEEP predictions. Any
        # intervening ADVANCE/ROLLBACK request breaks that streak, even when
        # the closed gate correctly prevents the request from changing state.
        self.keep_streak = 0
        gate_open = bool(
            self.transition_armed
            and self.dwell_frames >= min_dwell_frames
            and not (action == ADVANCE and self.terminal)
            and not (action == ROLLBACK and self.active_idx == 0)
        )
        applied = bool(legal_candidate and gate_open)
        if applied:
            self.active_idx = expected_idx
            self.transition_armed = False
            self.keep_streak = 0
            self.dwell_frames = 0
            self.last_transition_action = action
            # Boundary i separates ordinal i and i+1 in either direction.
            self.last_consumed_boundary_idx = (
                before_idx if action == ADVANCE else before_idx - 1
            )
            self.last_consumed_boundary_action = action
            self.transition_epoch += 1
            reason = "applied"
        elif not legal_candidate:
            self.dwell_frames += 1
            reason = "illegal_candidate"
        elif not self.transition_armed:
            self.dwell_frames += 1
            reason = "not_rearmed"
        elif self.dwell_frames < min_dwell_frames:
            self.dwell_frames += 1
            reason = "min_dwell"
        elif action == ROLLBACK and before_idx == 0:
            self.dwell_frames += 1
            reason = "at_plan_start"
        else:
            self.dwell_frames += 1
            reason = "terminal"

        return PlannerTransition(
            action=action,
            before_idx=before_idx,
            expected_idx=expected_idx,
            candidate_idx=candidate_idx,
            candidate_instruction=candidate_instruction,
            legal_candidate=legal_candidate,
            gate_open=gate_open,
            applied=applied,
            reason=reason,
            after_idx=self.active_idx,
            terminal_after=self.terminal,
        )
