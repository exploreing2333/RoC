"""Collator for continuous episode progress plus subtask NTP supervision."""

from __future__ import annotations
import copy
import json
from typing import Dict, List, Optional, Sequence
import torch
from monitor.data.collators.rbm_heads import RBMBatchCollator
from monitor.data.collators.utils import convert_frames_to_pil_images, pad_list_to_max
from monitor.data.dataset_types import ProgressSample
from monitor.robot_state import (
    ROBOT_STATE_DIM,
    ROBOT_STATE_TOKEN as ROBOT_STATE_MARKER,
    validate_robot_state_schema,
)
from monitor.subtask_planner import (
    ADVANCE,
    KEEP,
    PLANNER_ACTIONS,
    ROLLBACK,
    TASK_COMPLETE,
    format_plan,
)


class SubtaskRBMBatchCollator(RBMBatchCollator):
    """Build the shared train/inference prompt and assistant-only labels.

    The absolute-ordinal protocol always supervises one grammar:
    ``active_idx + current plan line + full plan``.  The prompt contains only
    a bounded committed ``current_idx/frontier_idx`` memory and an optional
    cached draft plan. The current annotation target and any uncommitted
    transition are never serialized. At inference, decoding may stop at the
    plan marker on normal observations without changing the autoregressive
    prefix distribution.
    The legacy action protocol remains readable for old checkpoints.
    """

    ACTION_KEEP_TEXT = KEEP
    ACTION_ADVANCE_TEXT = ADVANCE
    ACTION_ROLLBACK_TEXT = ROLLBACK
    ACTION_TO_ID = {action: idx for (idx, action) in enumerate(PLANNER_ACTIONS)}
    INSTRUCTION_TOKEN = "<|instruction_token|>"
    PLAN_TOKEN = "<|plan_token|>"
    DONE_TOKEN = "<|done_token|>"
    VISUAL_SUBTASK_GROUND_TOKEN = "<|subtask_ground_token|>"
    ROBOT_STATE_TOKEN = ROBOT_STATE_MARKER
    TEMPORAL_STRATEGY_IDS = {
        "subtask_prefix": 0,
        "subtask_forward": 0,
        "subtask_reverse": 1,
        "subtask_rewind": 2,
        "subtask_bootstrap": 3,
        "subtask_plan_refinement": 3,
    }
    SAMPLE_ROLE_IDS = {
        "boundary_positive_exact": 0,
        "boundary_positive_stale": 1,
        "hard_negative": 2,
        "interior": 3,
        "bootstrap": 4,
        "rollback_positive": 5,
        "rearm_keep_after_advance": 6,
        "rearm_keep_after_rollback": 7,
        "catchup_advance": 8,
        "catchup_post_advance_keep": 9,
        "long_rearmed_keep": 10,
        "plan_refinement": 11,
        "plan_commit": 12,
        "frozen_state": 13,
        "paired_forward_anchor": 14,
        "paired_reverse": 15,
        "paired_catchup": 16,
        "paired_post_recovery": 17,
        "paired_post_natural_twin": 18,
        "transition_candidate_first": 19,
        "transition_candidate_second": 20,
        "paired_recovery_natural_candidate": 21,
        "paired_recovery_transition_candidate": 22,
        "paired_recovery_natural_committed": 23,
        "paired_recovery_transition_committed": 24,
        "paired_reverse_history_repair": 25,
        "paired_catchup_history_repair": 26,
        "paired_post_recovery_history_repair": 27,
        "paired_recovery_natural_candidate_first": 28,
        "paired_recovery_transition_candidate_first": 29,
        "paired_recovery_natural_candidate_second": 30,
        "paired_recovery_transition_candidate_second": 31,
        "next_subtask_init": 32,
        "next_subtask_keep": 33,
        "next_subtask_advance": 34,
        "next_subtask_terminal": 35,
        "current_subtask_initial": 36,
        "current_subtask_interior": 37,
        "current_subtask_pre_boundary": 38,
        "current_subtask_post_boundary": 39,
        "lingbot_initial_grounding": 40,
        "lingbot_current_echo": 41,
        "lingbot_boundary_crossing_first": 42,
        "lingbot_boundary_crossing_second": 43,
        "gigabrain_current_grounding": 44,
        "compact_initial_grounding": 50,
        "compact_direct_grounding": 51,
        "compact_boundary_echo": 52,
        "compact_boundary_advance": 53,
        "compact_terminal_echo": 54,
        "compact_terminal_complete": 55,
        "causal_initial_plan": 56,
        "causal_pre_completion": 57,
        "causal_completion_plan": 58,
        "causal_postcommit_preaction": 59,
        "causal_terminal_pre_completion": 60,
        "causal_terminal_completion_plan": 61,
        "causal_terminal_interior": 62,
        "causal_completion_recovery_plan": 63,
        "causal_falsehistory_pre_completion": 64,
        "causal_hard_pre_completion": 65,
        "causal_terminal_hard_pre_completion": 66,
        "cortex_initial": 67,
        "cortex_stable": 68,
        "cortex_transition": 69,
        "cortex_terminal": 70,
        "cortex_post_boundary": 71,
        "cortex_pre_boundary": 72,
        "cortex_pre_boundary_postcommit": 73,
        "cortex_postcommit_continuation": 74,
        "cortex_factual_replay_keep": 75,
    }

    def __init__(
        self,
        *args,
        use_visual_subtask_grounding_token: bool = False,
        use_progress_token_subtask_contrastive_auxiliary: bool = False,
        use_task_only_subtask_auxiliary: bool = False,
        completed_history_attention_mask_ratio: float = 0.0,
        completed_history_attention_mask_max_items: int = 0,
        dense_current_subtask_conditioning: bool = False,
        causal_done_token_position: str = "user_query",
        causal_language_schema: str = "subtask",
        uniform_terminal_prompt: bool = False,
        event_instance_memory: bool = False,
        use_numeric_done_as_language_token: bool = False,
        use_joint_done_log_opinion_pool: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.event_instance_memory = bool(event_instance_memory)
        self.use_visual_subtask_grounding_token = bool(
            use_visual_subtask_grounding_token
        )
        self.use_progress_token_subtask_contrastive_auxiliary = bool(
            use_progress_token_subtask_contrastive_auxiliary
        )
        self.use_task_only_subtask_auxiliary = bool(use_task_only_subtask_auxiliary)
        self.completed_history_attention_mask_ratio = float(
            completed_history_attention_mask_ratio
        )
        if not 0.0 <= self.completed_history_attention_mask_ratio <= 1.0:
            raise ValueError("completed_history_attention_mask_ratio must be in [0, 1]")
        self.completed_history_attention_mask_max_items = int(
            completed_history_attention_mask_max_items
        )
        if self.completed_history_attention_mask_max_items < 0:
            raise ValueError(
                "completed_history_attention_mask_max_items must be non-negative"
            )
        self.dense_current_subtask_conditioning = bool(
            dense_current_subtask_conditioning
        )
        self.causal_done_token_position = str(causal_done_token_position)
        self.causal_language_schema = str(causal_language_schema).lower()
        if self.causal_language_schema not in {
            "subtask",
            "current_subtask_memory_update",
        }:
            raise ValueError(
                "causal_language_schema must be 'subtask' or 'current_subtask_memory_update'"
            )
        self.uniform_terminal_prompt = bool(uniform_terminal_prompt)
        self.use_numeric_done_as_language_token = bool(
            use_numeric_done_as_language_token
        )
        self.use_joint_done_log_opinion_pool = bool(use_joint_done_log_opinion_pool)
        if (
            self.use_numeric_done_as_language_token
            and self.use_joint_done_log_opinion_pool
        ):
            raise ValueError(
                "Success-only and joint-opinion-pool done modes are exclusive"
            )
        if self.causal_done_token_position not in {"user_query", "assistant_prefix"}:
            raise ValueError(
                "causal_done_token_position must be 'user_query' or 'assistant_prefix'"
            )

    def _assistant_content(self, sample: ProgressSample) -> str:
        """Serialize one training assistant turn under the saved prompt contract.

        The assistant-prefix completion marker is a fixed latent/readout token,
        not a generated target. Field masking later selects only the compact
        JSON target, leaving this marker label-free while allowing its hidden
        state to predict the first JSON token.
        """
        target = self._assistant_target(sample)
        position = getattr(self, "causal_done_token_position", "user_query")
        if position != "assistant_prefix":
            return target
        protocol = getattr(sample, "planner_protocol", "action")
        if protocol != "dense_causal_planner":
            raise ValueError(
                "assistant-prefix done is supported only by the subtask-only dense_causal_planner"
            )
        return target

    def _relocate_done_token_to_assistant_prefix(
        self, batch_inputs: Dict[str, torch.Tensor]
    ) -> None:
        """Move the existing done readout after the assistant generation header.

        Relocating after tokenization preserves sequence length and every
        non-marker token id. JSON therefore keeps its exact baseline RoPE
        coordinate, while the tokens crossed by the marker shift by the one
        position intrinsic to the requested move. At inference the marker is
        the final prefill token; in training it immediately precedes JSON.
        """
        input_ids = batch_inputs["input_ids"]
        attention_mask = batch_inputs["attention_mask"]
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                "Assistant-prefix done requires aligned 2-D ids and attention"
            )
        tokenizer = self.tokenizer or self.processor.tokenizer
        done_token_id = tokenizer.convert_tokens_to_ids(self.DONE_TOKEN)
        invalid_id = getattr(tokenizer, "unk_token_id", None)
        if done_token_id is None or done_token_id < 0 or done_token_id == invalid_id:
            raise ValueError(f"Tokenizer is missing required token {self.DONE_TOKEN}")
        done_counts = input_ids.eq(done_token_id).sum(dim=1)
        if not torch.all(done_counts.eq(1)):
            raise ValueError(
                f"Assistant-prefix relocation requires exactly one existing completion marker per row; got {done_counts.tolist()}"
            )
        valid_lengths = attention_mask.to(dtype=torch.long).sum(dim=1)
        positions = torch.arange(
            input_ids.shape[1], device=attention_mask.device
        ).unsqueeze(0)
        expected_validity = positions.lt(valid_lengths.unsqueeze(1))
        if not torch.equal(attention_mask.bool(), expected_validity):
            raise ValueError(
                "Assistant-prefix insertion requires contiguous right padding"
            )
        assistant_prompt_ids = self._assistant_prompt_token_ids()
        relocated = input_ids.clone()
        for row, raw_length in enumerate(valid_lengths.tolist()):
            length = int(raw_length)
            valid_ids = input_ids[row, :length]
            old_position = int(
                torch.nonzero(valid_ids.eq(done_token_id), as_tuple=False).item()
            )
            without_marker = torch.cat(
                [valid_ids[:old_position], valid_ids[old_position + 1 :]], dim=0
            )
            prompt_start = self._find_last_subsequence(
                without_marker, assistant_prompt_ids, int(without_marker.numel())
            )
            if prompt_start < 0:
                raise ValueError(
                    "Could not locate assistant generation header while relocating completion marker"
                )
            destination = prompt_start + len(assistant_prompt_ids)
            moved = torch.cat(
                [
                    without_marker[:destination],
                    without_marker.new_tensor([int(done_token_id)]),
                    without_marker[destination:],
                ],
                dim=0,
            )
            if moved.numel() != length:
                raise RuntimeError(
                    "Completion-marker relocation changed valid sequence length"
                )
            relocated[row, :length] = moved
        batch_inputs["input_ids"] = relocated

    @staticmethod
    def _task_only_subtask_sample(sample: ProgressSample) -> ProgressSample:
        """Build GigaBrain's task+vision -> exact subtask training view.

        The source frames and target instruction are shared with the deployed
        planner row.  Only the prompt protocol changes: completed language,
        current-subtask text, done labels, ordinals, and plans are absent.
        Keeping this as a second view leaves the clean-history V22 objective
        intact instead of replacing a fraction of its training examples.
        """
        if getattr(sample, "planner_protocol", None) not in {
            "dense_causal_planner",
            "joint_dense_causal_planner",
        }:
            raise ValueError(
                "Task-only subtask auxiliary supervision requires a dense causal planner source row"
            )
        if not sample.target_instruction:
            raise ValueError(
                "Task-only subtask auxiliary supervision needs an exact target"
            )
        updates = {
            "planner_protocol": "current_subtask",
            "completed_subtasks": [],
            "active_subtask": None,
            "active_subtask_idx": None,
            "target_done": None,
            "target_action": None,
            "language_supervision": True,
            "prompt_plan_subtasks": [],
            "execution_history": [],
        }
        if hasattr(sample, "model_copy"):
            return sample.model_copy(deep=False, update=updates)
        auxiliary = copy.copy(sample)
        for key, value in updates.items():
            setattr(auxiliary, key, value)
        return auxiliary

    def _build_task_only_subtask_auxiliary_batch(
        self,
        progress_samples: List[ProgressSample],
        main_inputs: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Tokenize a history-blind exact-subtask branch on identical images."""
        auxiliary_samples = [
            self._task_only_subtask_sample(sample) for sample in progress_samples
        ]
        user_messages = [
            self._build_user_message(sample) for sample in auxiliary_samples
        ]
        full_messages = [
            user_message
            + [{"role": "assistant", "content": self._assistant_target(sample)}]
            for (user_message, sample) in zip(user_messages, auxiliary_samples)
        ]
        auxiliary_inputs = self._process_conversation(
            full_messages, add_generation_prompt=False
        )
        auxiliary_inputs["labels"] = self._make_assistant_labels(auxiliary_inputs)
        instruction_mask = self._make_instruction_only_mask(auxiliary_inputs["labels"])
        auxiliary_inputs["labels"] = auxiliary_inputs["labels"].masked_fill(
            ~instruction_mask, -100
        )
        auxiliary_inputs["instruction_token_mask"] = instruction_mask
        auxiliary_inputs["planner_protocol_id"] = torch.full(
            (len(auxiliary_samples),), 3, dtype=torch.long
        )
        for key in (
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
        ):
            main_value = main_inputs.get(key)
            auxiliary_value = auxiliary_inputs.get(key)
            if (main_value is None) != (auxiliary_value is None):
                raise ValueError(
                    f"Task-only auxiliary visual field {key} differs from main view"
                )
            if main_value is not None:
                if main_value.shape != auxiliary_value.shape or not torch.equal(
                    main_value, auxiliary_value
                ):
                    raise ValueError(
                        f"Task-only auxiliary must reuse exactly the deployed causal images; field {key} changed"
                    )
                auxiliary_inputs.pop(key)
        return auxiliary_inputs

    def _add_single_image(
        self,
        content: List[Dict],
        image,
        content_extras: Dict,
        *,
        include_robot_state: bool,
        include_progress: bool,
    ) -> None:
        content.append({"type": "image", "image": image, **content_extras})
        suffix = self.ROBOT_STATE_TOKEN if include_robot_state else ""
        if include_progress:
            suffix += "<|prog_token|>"
        if suffix:
            content.append({"type": "text", "text": suffix})

    @staticmethod
    def _progress_supervision_slots(
        sample: ProgressSample, frame_count: int
    ) -> List[int]:
        metadata = getattr(sample.trajectory, "metadata", None) or {}
        raw_slots = metadata.get("progress_supervision_slots")
        slots = (
            list(range(frame_count))
            if raw_slots is None
            else [int(value) for value in raw_slots]
        )
        if (
            not slots
            or slots != sorted(set(slots))
            or slots[-1] >= frame_count
            or (slots[0] < 0)
        ):
            raise ValueError(
                "progress_supervision_slots must be unique ordered frame positions"
            )
        targets = getattr(sample.trajectory, "target_progress", None)
        if targets is not None and len(targets) != len(slots):
            raise ValueError(
                f"Progress target/token count mismatch: targets={len(targets)}, slots={slots}"
            )
        return slots

    @staticmethod
    def _assistant_target(sample: ProgressSample) -> str:
        protocol = getattr(sample, "planner_protocol", "action")
        if protocol == "joint_dense_causal_planner":
            if sample.target_done is None or not sample.target_instruction:
                raise ValueError(
                    "joint_dense_causal_planner requires done plus one target subtask"
                )
            return json.dumps(
                {
                    "done": bool(sample.target_done),
                    "subtask": sample.target_instruction.strip(),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        if protocol in {
            "compact_planner",
            "causal_planner",
            "dense_causal_planner",
            "cortex_progress_planner",
        }:
            if sample.target_done is None or not sample.target_instruction:
                raise ValueError(f"{protocol} requires done plus one target subtask")
            if (
                protocol
                in {"causal_planner", "dense_causal_planner", "cortex_progress_planner"}
                and getattr(sample, "causal_language_schema", "subtask")
                == "current_subtask_memory_update"
            ):
                target_subtask = sample.target_instruction.strip()
                if target_subtask == TASK_COMPLETE:
                    target_subtask = "task_completed"
                memory_update = sample.target_memory_update
                return json.dumps(
                    {
                        "current_subtask": target_subtask,
                        "memory_update": memory_update.strip()
                        if memory_update is not None
                        else None,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            return json.dumps(
                {"subtask": sample.target_instruction.strip()},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        if protocol == "lingbot_planner":
            if (
                sample.target_done is None
                or not sample.target_instruction
                or (not sample.target_generation_instruction)
                or (not sample.target_local_scene_description)
            ):
                raise ValueError(
                    "lingbot_planner requires done plus all three textual fields"
                )
            return json.dumps(
                {
                    "done": bool(sample.target_done),
                    "instruction": sample.target_instruction.strip(),
                    "generation_instruction": sample.target_generation_instruction.strip(),
                    "local_scene_description": sample.target_local_scene_description.strip(),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        if protocol == "absolute_ordinal":
            if sample.target_subtask_idx is None or sample.target_instruction is None:
                raise ValueError(
                    "Absolute-ordinal samples require target_subtask_idx and target_instruction"
                )
            prefix = f"active_idx={int(sample.target_subtask_idx)}{SubtaskRBMBatchCollator.INSTRUCTION_TOKEN}"
            return (
                prefix
                + f"[{int(sample.target_subtask_idx)}] {sample.target_instruction}"
                + SubtaskRBMBatchCollator.PLAN_TOKEN
                + format_plan(sample.plan_subtasks)
            )
        if protocol == "next_subtask":
            if (
                sample.target_action not in {KEEP, ADVANCE}
                or not sample.target_instruction
            ):
                raise ValueError(
                    "next_subtask requires KEEP/ADVANCE plus one target instruction"
                )
            return f"{sample.target_action}{SubtaskRBMBatchCollator.INSTRUCTION_TOKEN}{sample.target_instruction.strip()}"
        if protocol == "current_subtask":
            if not sample.target_instruction:
                raise ValueError("current_subtask requires one target instruction")
            return f"{SubtaskRBMBatchCollator.INSTRUCTION_TOKEN}{sample.target_instruction.strip()}"
        if sample.target_action not in PLANNER_ACTIONS:
            raise ValueError("SubtaskRBMBatchCollator requires a valid target_action")
        if sample.planner_bootstrap:
            payload = format_plan(sample.plan_subtasks)
            return f"{sample.target_action}{SubtaskRBMBatchCollator.INSTRUCTION_TOKEN}{payload}"
        return str(sample.target_action)

    def _build_user_message(self, sample: ProgressSample) -> List[Dict]:
        protocol = getattr(sample, "planner_protocol", "action")
        trajectory_metadata = sample.trajectory.metadata or {}
        external_task_termination = bool(
            trajectory_metadata.get("external_task_termination", False)
        )
        uniform_terminal_prompt = bool(getattr(self, "uniform_terminal_prompt", False))
        is_bootstrap = bool(getattr(sample, "planner_bootstrap", False))
        is_absolute = protocol == "absolute_ordinal"
        is_next_subtask = protocol == "next_subtask"
        is_current_subtask = protocol == "current_subtask"
        is_lingbot_planner = protocol == "lingbot_planner"
        is_compact_planner = protocol == "compact_planner"
        is_causal_planner = protocol in {
            "causal_planner",
            "dense_causal_planner",
            "joint_dense_causal_planner",
            "cortex_progress_planner",
        }
        is_dense_causal_planner = protocol in {
            "dense_causal_planner",
            "joint_dense_causal_planner",
            "cortex_progress_planner",
        }
        is_joint_dense_causal_planner = protocol == "joint_dense_causal_planner"
        is_cortex_progress_planner = protocol == "cortex_progress_planner"
        assistant_prefix_done = (
            getattr(self, "causal_done_token_position", "user_query")
            == "assistant_prefix"
            and protocol == "dense_causal_planner"
        )
        if (
            getattr(self, "causal_done_token_position", "user_query")
            == "assistant_prefix"
            and is_causal_planner
            and (protocol != "dense_causal_planner")
        ):
            raise ValueError(
                "assistant-prefix done requires dense_causal_planner with subtask-only language output"
            )
        is_direct_subtask = (
            is_next_subtask
            or is_current_subtask
            or is_lingbot_planner
            or is_compact_planner
            or is_causal_planner
        )
        action_prompt_plan = list(getattr(sample, "prompt_plan_subtasks", []) or [])
        if (
            not is_absolute
            and (not is_direct_subtask)
            and (not is_bootstrap)
            and (not action_prompt_plan)
        ):
            if (
                getattr(sample, "planner_plan_source", "annotation")
                == "model_bootstrap_cache"
            ):
                raise ValueError(
                    "Predicted-plan samples must never fall back to the reference plan"
                )
            action_prompt_plan = list(sample.plan_subtasks)
        if (
            not is_absolute
            and (not is_direct_subtask)
            and (not is_bootstrap)
            and (sample.active_subtask is None)
        ):
            raise ValueError("SubtaskRBMBatchCollator requires active_subtask")
        if is_bootstrap and (
            sample.active_subtask is not None or sample.completed_subtasks
        ):
            raise ValueError(
                "Planner bootstrap must not receive annotation-derived scheduler state"
            )
        if is_causal_planner:
            if is_bootstrap:
                raise ValueError("causal_planner has no full-plan bootstrap phase")
            if action_prompt_plan:
                raise ValueError("causal_planner must not receive a complete plan")
            if (
                sample.target_generation_instruction is not None
                or sample.target_local_scene_description is not None
            ):
                raise ValueError(
                    "causal_planner forbids generated CoT, scene, and policy pseudo-labels"
                )
            sample_language_schema = str(
                getattr(sample, "causal_language_schema", "subtask")
            ).lower()
            collator_language_schema = str(
                getattr(self, "causal_language_schema", "subtask")
            ).lower()
            if (
                not getattr(self, "inference", False)
                and sample_language_schema != collator_language_schema
            ):
                raise ValueError(
                    f"Causal sample/collator language schema mismatch: {sample_language_schema!r} vs {collator_language_schema!r}"
                )
            initial_role = sample.sample_role in {
                "causal_initial_plan",
                "cortex_initial",
            }
            language_roles = {
                "causal_initial_plan",
                "causal_completion_plan",
                "causal_terminal_completion_plan",
            }
            if initial_role:
                if sample.active_subtask is not None or sample.completed_subtasks:
                    raise ValueError(
                        "causal_planner initialization must have no current/history"
                    )
            elif not is_dense_causal_planner and sample.active_subtask is None:
                raise ValueError(
                    "causal_planner completion queries require the current subtask"
                )
            elif is_dense_causal_planner:
                condition_on_current = bool(
                    getattr(self, "dense_current_subtask_conditioning", False)
                )
                if (
                    condition_on_current
                    and sample.active_subtask is None
                    and (not initial_role)
                ):
                    raise ValueError(
                        "skill-conditioned dense causal rows require the current subtask"
                    )
                if not condition_on_current and sample.active_subtask is not None:
                    raise ValueError(
                        "unconditioned dense causal rows forbid current-subtask prompt text"
                    )
            if not getattr(self, "inference", False):
                if sample.target_done is None or not sample.target_instruction:
                    raise ValueError(
                        "causal_planner requires subtask-done and next-subtask targets"
                    )
                expected_language = (
                    True
                    if is_dense_causal_planner
                    else sample.sample_role in language_roles
                )
                if bool(sample.language_supervision) != expected_language:
                    raise ValueError(
                        "Causal language-supervision rows violate the saved event-gated/dense protocol contract"
                    )
                if not is_dense_causal_planner:
                    if (
                        expected_language
                        and sample.sample_role != "causal_initial_plan"
                    ):
                        if not sample.target_done:
                            raise ValueError(
                                "causal completion planning must have done=true"
                            )
                    elif sample.target_done:
                        raise ValueError(
                            "causal non-planning rows must have done=false"
                        )
                if (
                    sample.sample_role == "causal_terminal_completion_plan"
                    and sample.target_instruction != TASK_COMPLETE
                ):
                    raise ValueError("Terminal completion must plan TASK_COMPLETE")
                if sample_language_schema == "current_subtask_memory_update":
                    expected_update = (
                        sample.active_subtask if bool(sample.target_done) else None
                    )
                    if sample.target_memory_update != expected_update:
                        raise ValueError(
                            "Cortex delta-memory target must be null on KEEP and exactly the supplied current subtask on ADVANCE"
                        )
        elif is_compact_planner:
            if is_bootstrap:
                raise ValueError("compact_planner has no full-plan bootstrap phase")
            if action_prompt_plan:
                raise ValueError("compact_planner must not receive a complete plan")
            if not getattr(self, "inference", False):
                if sample.target_done is None or not sample.target_instruction:
                    raise ValueError(
                        "compact_planner requires done plus one target subtask"
                    )
                if (
                    sample.target_generation_instruction is not None
                    or sample.target_local_scene_description is not None
                ):
                    raise ValueError(
                        "compact_planner forbids generated instruction/scene pseudo-labels"
                    )
            if sample.active_subtask is not None or sample.completed_subtasks:
                raise ValueError(
                    "compact_planner is strictly state-free and forbids current/history prompt text"
                )
            if sample.sample_role == "compact_terminal_complete" and (
                not sample.target_done or sample.target_instruction != TASK_COMPLETE
            ):
                raise ValueError(
                    "Compact terminal completion must emit done=true and TASK_COMPLETE"
                )
        elif is_lingbot_planner:
            if is_bootstrap:
                raise ValueError("lingbot_planner has no full-plan bootstrap phase")
            if action_prompt_plan:
                raise ValueError("lingbot_planner must not receive a complete plan")
            if not getattr(self, "inference", False):
                if (
                    sample.target_done is None
                    or not sample.target_instruction
                    or (not sample.target_generation_instruction)
                    or (not sample.target_local_scene_description)
                ):
                    raise ValueError(
                        "lingbot_planner requires its complete four-field target"
                    )
            if sample.target_done:
                if sample.active_subtask is None:
                    raise ValueError(
                        "LingBot done=true boundary input must retain the just-finished current subtask"
                    )
            elif sample.sample_role == "lingbot_initial_grounding":
                if sample.active_subtask is not None or sample.completed_subtasks:
                    raise ValueError(
                        "Planner initialization must have no current/history state"
                    )
            elif sample.sample_role == "gigabrain_current_grounding":
                if sample.active_subtask is not None or sample.completed_subtasks:
                    raise ValueError(
                        "GigaBrain grounding must omit current and completed annotation history"
                    )
            elif sample.active_subtask is None:
                raise ValueError(
                    "LingBot done=false echo samples require a current subtask"
                )
        elif is_current_subtask:
            if is_bootstrap:
                raise ValueError("current_subtask has no full-plan bootstrap phase")
            if action_prompt_plan:
                raise ValueError("current_subtask must not receive a full plan")
            if sample.active_subtask is not None or sample.completed_subtasks:
                raise ValueError(
                    "current_subtask must not receive symbolic scheduler state"
                )
            if not getattr(self, "inference", False):
                if sample.target_action is not None:
                    raise ValueError(
                        "current_subtask must not supervise a status action"
                    )
                if not sample.target_instruction:
                    raise ValueError("current_subtask requires one target instruction")
        elif is_next_subtask:
            if is_bootstrap:
                raise ValueError("next_subtask has no full-plan bootstrap phase")
            if action_prompt_plan:
                raise ValueError("next_subtask must not receive a full plan")
            if not getattr(self, "inference", False):
                if sample.target_action not in {KEEP, ADVANCE}:
                    raise ValueError("next_subtask permits only KEEP or ADVANCE")
                if not sample.target_instruction:
                    raise ValueError("next_subtask requires one target instruction")
            is_init = sample.sample_role == "next_subtask_init"
            if is_init:
                if sample.active_subtask is not None or sample.completed_subtasks:
                    raise ValueError(
                        "next_subtask INIT must have empty current/history state"
                    )
            elif sample.active_subtask is None:
                raise ValueError(
                    "Non-INIT next_subtask samples require the current subtask"
                )
        elif not is_bootstrap:
            if not sample.plan_subtasks:
                raise ValueError("Initialized planner samples require plan_subtasks")
            if not is_absolute:
                if sample.active_subtask_idx is None:
                    raise ValueError(
                        "Initialized planner samples require active_subtask_idx"
                    )
                active_idx = int(sample.active_subtask_idx)
                if not 0 <= active_idx <= len(action_prompt_plan):
                    raise ValueError("active_subtask_idx is outside the prompt plan")
                if (
                    active_idx == len(action_prompt_plan)
                    and sample.active_subtask != TASK_COMPLETE
                ):
                    raise ValueError(
                        "Terminal planner ordinal requires active_subtask=TASK_COMPLETE"
                    )
                expected_completed = list(action_prompt_plan[:active_idx])
                if (
                    bool(getattr(sample, "planner_forward_only", False))
                    and list(sample.completed_subtasks) != expected_completed
                ):
                    raise ValueError(
                        "Completed-subtask memory must be the exact cached-plan prefix"
                    )
        frames = convert_frames_to_pil_images(
            sample.trajectory.frames, sample.trajectory.frames_shape
        )
        if not 1 <= len(frames) <= 11:
            raise ValueError(
                f"Expected one to eleven real causal frames, got {len(frames)}"
            )
        progress_slot_list = self._progress_supervision_slots(sample, len(frames))
        trajectory_metadata = getattr(sample.trajectory, "metadata", None) or {}
        progress_target_space = str(
            trajectory_metadata.get("progress_target_space", "local")
        ).lower()
        if progress_target_space not in {"local", "global"}:
            raise ValueError("Unknown progress_target_space in trajectory metadata")
        progress_scope = (
            "complete-task" if progress_target_space == "global" else "current-subtask"
        )
        frame_sampling = str(
            trajectory_metadata.get("frame_sampling", "causal_uniform")
        ).lower()
        if len(progress_slot_list) == len(frames):
            progress_request = (
                f"Estimate continuous {progress_scope} progress at every image. "
            )
        elif frame_sampling == "taskstart1_transition4_subtask3":
            progress_request = f"Use the first five images only as long-term visual memory. Estimate {progress_scope} progress only at the final three current-subtask observations. "
        elif frame_sampling == "global5_recent3":
            progress_request = f"Estimate {progress_scope} progress at each of the five long-horizon memory observations, then jointly estimate one current progress value from the final three local temporal observations. "
        elif frame_sampling == "global5full_recent3":
            progress_request = f"Estimate {progress_scope} progress at each of the five full-prefix long-horizon memory observations, then jointly estimate one current progress value from the final three local temporal observations. "
        elif frame_sampling == "uniform16s_then_gap6s_disjoint_random4s3":
            progress_request = f"Estimate {progress_scope} progress at each of the first five global observations, then jointly estimate one current progress value from the final three observations. The final unit is sampled from a state-independent two-to-four-second suffix strictly after the global group and may naturally cross a subtask boundary. "
        elif frame_sampling == "uniform16s_then_gap6s_random4s3":
            progress_request = f"Estimate {progress_scope} progress at each of the first five observations, then jointly estimate one current progress value from the final three observations. Up to and including 16 seconds, all eight positions uniformly cover the causal prefix; after 16 seconds, the first five cover 0..t-6s and the final three cover t-4s..t. "
        elif frame_sampling in {
            "global5_subtask3",
            "global5_disjoint_subtask3",
            "global5_multirate_subtask3",
            "global5_gap6s_random4s3",
            "uniform16s_then_gap6s_random4s3",
            "uniform16s_then_gap6s_disjoint_random4s3",
            "global5_subtaskspan3",
        }:
            progress_request = (
                f"Estimate {progress_scope} progress at each of the first five "
                + (
                    "remote observations uniformly covering 0 through t-6s, "
                    if frame_sampling == "global5_gap6s_random4s3"
                    else "Monitor long-horizon observations, "
                )
                + "then jointly estimate one current progress value from the final three "
                + (
                    "recent-window observations (two sampled history frames inside t-4s..t, followed by current t). "
                    if frame_sampling == "global5_gap6s_random4s3"
                    else "chronologically disjoint current-subtask observations (LingBot stride when available, otherwise a compressed start/mid/current suffix). "
                    if frame_sampling == "global5_disjoint_subtask3"
                    else "chronologically disjoint variable-rate observations (random two-to-four-second causal span, one sampled interior frame, and current). "
                    if frame_sampling == "global5_multirate_subtask3"
                    else "current-subtask observations (start, midpoint, current after a causal commit); during initialization the same slots complete Monitor's uniform-eight prefix. "
                    if frame_sampling == "global5_subtaskspan3"
                    else "disjoint current-subtask-clipped LingBot observations (approximately t-2s, t-1s, current). "
                )
            )
        elif frame_sampling == "global8_subtask3":
            progress_request = f"Estimate {progress_scope} progress at each of the first eight Monitor start-to-current observations. Then use the final three current-subtask-relative observations (start, midpoint, current) together with that global history to judge this subtask's completion. "
        elif frame_sampling == "global8_recent3":
            progress_request = f"Estimate {progress_scope} progress at each of the first eight Monitor start-to-current observations. Then use the final three recent observations (approximately t-2s, t-1s, t) together with that global history to judge this subtask's completion. "
        else:
            progress_request = f"Estimate {progress_scope} progress at the four global memory observations, then jointly estimate current progress after the four recent observations. "
        include_robot_state = (
            getattr(sample.trajectory, "robot_states", None) is not None
        )
        if include_robot_state:
            validate_robot_state_schema(sample.trajectory.robot_state_schema)
            states = torch.as_tensor(sample.trajectory.robot_states)
            if states.shape != (len(frames), ROBOT_STATE_DIM):
                raise ValueError(
                    f"robot_states must contain one 14-D row per causal image; got {tuple(states.shape)} for {len(frames)} images"
                )
            if not torch.isfinite(states).all():
                raise ValueError("robot_states contains non-finite values")
        (frames, content_extras) = self._prepare_frames_for_conversation(
            frames, prefix="subtask"
        )
        if not isinstance(frames, list):
            raise ValueError("SubtaskRBMBatchCollator requires use_multi_image=True")
        if is_absolute:
            prompt = f"You are a robot progress estimator and subtask scheduler. Complete task instruction: {sample.trajectory.task}\n{progress_request}Independently identify the absolute active ordinal from the causal observations. A cached draft and committed execution history are context, not the current-state answer, and may lag the final observation."
        elif is_causal_planner:
            if is_dense_causal_planner:
                prompt = f"You are a robot progress estimator and high-level subtask planner. Global task: {sample.trajectory.task}\n{progress_request}At every query, infer the executable subtask directly from the complete task, causal visual history, and confirmed completed-subtask history. Inside a subtask return the current instruction; when the visual completion window is reached, return the next instruction before its action begins."
                if (
                    is_cortex_progress_planner
                    and external_task_termination
                    and (not uniform_terminal_prompt)
                ):
                    prompt += " Whole-task success for this task is owned by an external checker, which stops execution before another planner query. Never emit task_completed."
            else:
                prompt = f"You are a robot progress estimator and high-level subtask planner. Global task: {sample.trajectory.task}\n{progress_request}Use only the causal observations and the current subtask supplied after them to judge whether that specific subtask is complete. A separate language branch plans an instruction only at initialization or completion."
        elif is_compact_planner:
            prompt = f"You are a robot progress estimator and high-level subtask planner. Global task: {sample.trajectory.task}\n{progress_request}A separate binary visual head predicts done=true only when the recent observation window crosses an internal subtask boundary or visibly completes the whole task; initialization and within-subtask continuation are done=false. Use the three causal keyframes at approximately t-2s, t-1s, and t to independently infer only the executable subtask for the language output. No previous subtask prediction or execution history is provided."
        elif is_lingbot_planner:
            prompt = f"You are a high-level robot planner. Global task: {sample.trajectory.task}\nUse the three causal keyframes at approximately t-2s, t-1s, and t together with the causal text history to infer the subtask context required now."
        elif is_current_subtask:
            prompt = f"You are a high-level robot planner and progress estimator. Global task: {sample.trajectory.task}\n{progress_request}Use the three causal keyframes (approximately t-2s, t-1s, t) to infer the current executable subtask directly from the instruction and visual state."
        elif is_next_subtask:
            prompt = f"You are a high-level robot planner and progress estimator. Global task: {sample.trajectory.task}\n{progress_request}Use the three causal keyframes (approximately t-2s, t-1s, t) to infer only the executable subtask needed now. Do not make or assume a complete task plan."
        elif is_bootstrap:
            prompt = f"You are a robot progress estimator and subtask scheduler. Global task: {sample.trajectory.task}\n{progress_request}The scheduler is uninitialized: decompose the global task into one ordered executable plan with explicit zero-based ordinals."
        else:
            prompt = f"You are a robot progress estimator and subtask scheduler. Global task: {sample.trajectory.task}\n{progress_request}After the current observation and planner state, emit exactly one planner-action token."
        content: List[Dict] = [{"type": "text", "text": prompt}]
        if not is_absolute and (not is_direct_subtask) and (not is_bootstrap):
            content.append(
                {
                    "type": "text",
                    "text": f"Planner plan (static ordered memory; duplicate text is allowed):\n{format_plan(action_prompt_plan)}\n",
                }
            )
        if is_cortex_progress_planner:
            current = sample.active_subtask or "<NONE>"
            content.append(
                {
                    "type": "text",
                    "text": f"Supplied current subtask state for this event-local visual timeline:\n{current}\n",
                }
            )
        progress_slots = set(progress_slot_list)
        if frame_sampling in {
            "taskstart1_transition4_subtask3",
            "global5_subtask3",
            "global5_disjoint_subtask3",
            "global5_multirate_subtask3",
            "global5_gap6s_random4s3",
            "uniform16s_then_gap6s_random4s3",
            "uniform16s_then_gap6s_disjoint_random4s3",
            "global5_subtaskspan3",
            "global8_subtask3",
            "global8_recent3",
        }:
            content.append(
                {
                    "type": "text",
                    "text": "Hybrid global observations (first five): Monitor uniform-prefix anchors through 16s, then uniform 0..t-6s anchors. The final unit is sampled separately from the later causal suffix:\n"
                    if frame_sampling == "uniform16s_then_gap6s_disjoint_random4s3"
                    else "Long-term visual memory: episode start followed by up to four committed subtask-transition snapshots (missing slots are masked):\n"
                    if frame_sampling == "taskstart1_transition4_subtask3"
                    else "Hybrid causal observations: uniform eight over 0..t through 16s, then five remote observations over 0..t-6s plus three recent observations over t-4s..t:\n"
                    if frame_sampling == "uniform16s_then_gap6s_random4s3"
                    else "Remote causal observations, uniform over 0..t-6s (5):\n"
                    if frame_sampling == "global5_gap6s_random4s3"
                    else "Monitor sparse causal memory observations (5):\n"
                    if frame_sampling
                    in {
                        "global5_subtask3",
                        "global5_disjoint_subtask3",
                        "global5_multirate_subtask3",
                        "global5_subtaskspan3",
                    }
                    else "Global causal task observations (8):\n",
                }
            )
        for frame_idx, image in enumerate(frames):
            local_start_position = (
                5
                if frame_sampling
                in {
                    "taskstart1_transition4_subtask3",
                    "global5_subtask3",
                    "global5_disjoint_subtask3",
                    "global5_multirate_subtask3",
                    "global5_gap6s_random4s3",
                    "uniform16s_then_gap6s_random4s3",
                    "uniform16s_then_gap6s_disjoint_random4s3",
                    "global5_subtaskspan3",
                }
                else 8
            )
            if (
                frame_sampling
                in {
                    "taskstart1_transition4_subtask3",
                    "global5_subtask3",
                    "global5_disjoint_subtask3",
                    "global5_multirate_subtask3",
                    "global5_gap6s_random4s3",
                    "uniform16s_then_gap6s_random4s3",
                    "uniform16s_then_gap6s_disjoint_random4s3",
                    "global5_subtaskspan3",
                    "global8_subtask3",
                    "global8_recent3",
                }
                and frame_idx == local_start_position
            ):
                content.append(
                    {
                        "type": "text",
                        "text": "Current-subtask observations (start, midpoint, current; unavailable repeated slots are masked):\n"
                        if frame_sampling == "taskstart1_transition4_subtask3"
                        else "Disjoint state-independent recent temporal unit (random feasible two-to-four-second span during training; deterministic expected span at deployment; current t retained):\n"
                        if frame_sampling == "uniform16s_then_gap6s_disjoint_random4s3"
                        else "Final three-position temporal unit (uniform-prefix anchors through 16s; two t-4s..t history views and current t after 16s):\n"
                        if frame_sampling == "uniform16s_then_gap6s_random4s3"
                        else "Current-subtask causal temporal observations (approximately t-2s, t-1s, current; clipped at the causal subtask start):\n"
                        if frame_sampling
                        in {"global5_subtask3", "global5_disjoint_subtask3"}
                        else "Recent causal temporal observations (two sampled history frames inside t-4s..t, followed by current t):\n"
                        if frame_sampling == "global5_gap6s_random4s3"
                        else "Current-subtask causal multi-rate observations (earlier suffix, later suffix, current):\n"
                        if frame_sampling == "global5_multirate_subtask3"
                        else "Current-subtask causal temporal observations (initial Monitor continuation, or after a commit: start, midpoint, current):\n"
                        if frame_sampling == "global5_subtaskspan3"
                        else "Current-subtask causal temporal observations (start, midpoint, current):\n"
                        if frame_sampling == "global8_subtask3"
                        else "Recent causal temporal observations (approximately t-2s, t-1s, current):\n",
                    }
                )
            self._add_single_image(
                content,
                image,
                content_extras,
                include_robot_state=include_robot_state,
                include_progress=frame_idx in progress_slots,
            )
        if is_absolute:
            prompt_plan = list(getattr(sample, "prompt_plan_subtasks", []) or [])
            if not prompt_plan and getattr(sample, "planner_plan_frozen", True):
                prompt_plan = list(sample.plan_subtasks)
            draft_text = format_plan(prompt_plan) if prompt_plan else "<EMPTY>"
            history = list(getattr(sample, "execution_history", []) or [])
            canonical_memory = (
                len(history) == 2
                and history[0].startswith("current_idx=")
                and history[1].startswith("frontier_idx=")
            )
            history_text = "\n".join(history) if history else "<EMPTY>"
            if canonical_memory:
                memory_header = "Committed planner memory (fixed schema; the newest visual transition may not be committed yet):\n"
            else:
                memory_header = "Committed execution history (append-only and causal; the newest visual transition may not be committed yet):\n"
            state_text = f"Cached draft plan (it may be incomplete; do not assume it is the current-state answer):\n{draft_text}\n{memory_header}{history_text}\nThe final image above is the current observation. Return exactly 'active_idx=N{self.INSTRUCTION_TOKEN}[N] current instruction{self.PLAN_TOKEN}' followed by the complete ordered plan, one line per subtask in '[0] instruction' format. Ordinals must be contiguous from zero. Use [K] TASK_COMPLETE as the current line only after all K executable subtasks; never include TASK_COMPLETE inside the plan."
        elif is_causal_planner:
            completed = (
                "\n".join((f"- {item}" for item in sample.completed_subtasks))
                if sample.completed_subtasks
                else "<EMPTY>"
            )
            if is_dense_causal_planner:
                if getattr(self, "use_visual_subtask_grounding_token", False):
                    content.append(
                        {
                            "type": "text",
                            "text": "Visual task-state grounding from the global instruction and causal observations only: ",
                        }
                    )
                    content.append(
                        {"type": "text", "text": self.VISUAL_SUBTASK_GROUND_TOKEN}
                    )
                condition_on_current = bool(
                    getattr(self, "dense_current_subtask_conditioning", False)
                )
                if condition_on_current:
                    current = sample.active_subtask or "<NONE>"
                    if is_cortex_progress_planner:
                        content.append(
                            {"type": "text", "text": "Subtask-completion query: "}
                        )
                    else:
                        content.append(
                            {
                                "type": "text",
                                "text": f"Current subtask whose physical outcome is being verified:\n{current}\nSubtask-completion query: ",
                            }
                        )
                    content.append({"type": "text", "text": self.DONE_TOKEN})
                    content.append(
                        {
                            "type": "text",
                            "text": f"\nConfirmed completed-subtask history (planning context only):\n{completed}\n",
                        }
                    )
                else:
                    content.append(
                        {
                            "type": "text",
                            "text": f"Confirmed completed-subtask history (context, not the current-state answer):\n{completed}\nSubtask-completion query: ",
                        }
                    )
                    content.append({"type": "text", "text": self.DONE_TOKEN})
                if is_joint_dense_causal_planner:
                    state_text = "\nThe final image is the current observation. Return only one compact JSON object with fields in this exact order: done, subtask. done judges completion of the current subtask, never whole-task success. Return the current executable subtask when done=false, the next subtask when done=true, and TASK_COMPLETE only after visible completion of the final subtask. The independent Monitor numeric success head remains the deployed done output; this textual done is joint semantic supervision for planning. Do not emit progress, a complete plan, ordinal, scene description, generation instruction, or chain of thought."
                elif (
                    getattr(self, "causal_language_schema", "subtask")
                    == "current_subtask_memory_update"
                ):
                    temporal_text = (
                        "\nAll images are real observations uniformly sampled from the start of the supplied current subtask through now; missing early positions are masked rather than filled with repeated images. Earlier task-scale history is represented only by completed-subtask memory. "
                        if frame_sampling == "subtask_uniform"
                        else "\nThe first five images are long-horizon task history. The final three images are the recent current-state window and the last image is the current observation. "
                    )
                    if uniform_terminal_prompt:
                        terminal_rule = (
                            "and task_completed is the terminal schema value. "
                        )
                    else:
                        terminal_rule = (
                            "Whole-task success is owned by an external checker; never emit task_completed. "
                            if external_task_termination
                            else "and use task_completed only after the final subtask. "
                        )
                    state_text = (
                        temporal_text
                        + "Return only one compact JSON object with fields in this exact order: current_subtask, memory_update. Keep current_subtask unchanged while the supplied subtask is ongoing; switch it after visible completion, "
                        + terminal_rule
                        + "memory_update must be null when nothing completed and must contain only the just-completed supplied subtask when switching. Never copy the full memory. Progress and done are numeric heads and must not be emitted as text. Do not emit a skill, plan, ordinal, scene description, or chain of thought."
                    )
                    if getattr(self, "event_instance_memory", False):
                        state_text = (
                            temporal_text
                            + "Return only one compact JSON object with fields in this exact order: current_subtask, memory_update. Each completed-memory entry is one completed event instance; repeated identical entries represent separate executions and must not be deduplicated. While the supplied event is ongoing, keep current_subtask unchanged and memory_update null. After visible event completion, memory_update contains only the just-completed supplied event, and current_subtask names the next executable event. The next event may have exactly the same text. task_completed is the terminal schema value. Never copy the full memory. Progress and completion decisions are numeric heads; do not emit a skill, plan, ordinal, scene description, or chain of thought."
                        )
                else:
                    state_text = "\nThe final image is the current observation. Return the current executable subtask inside a segment, the next subtask throughout the annotated completion window, and TASK_COMPLETE only after visible completion of the final subtask. Return only one compact JSON object with exactly one field: subtask. Progress and current-subtask done are numeric heads and must not be emitted as text. Do not emit a complete plan, ordinal, scene description, generation instruction, or chain of thought."
            else:
                current = sample.active_subtask or "<NONE>"
                content.append(
                    {
                        "type": "text",
                        "text": f"Current subtask whose completion is being judged:\n{current}\nSubtask-completion query: ",
                    }
                )
                content.append({"type": "text", "text": self.DONE_TOKEN})
                state_text = f"\nCompleted subtask history (confirmed causal memory):\n{completed}\nAt initialization, return the first executable instruction. When the supplied current subtask has just completed, return the next executable instruction, or TASK_COMPLETE only after the final subtask completes. Return only one compact JSON object with exactly one field: subtask. Progress and current-subtask done are numeric heads and must not be emitted as text. Do not emit a complete plan, ordinal, scene description, generation instruction, or chain of thought."
        elif is_compact_planner:
            state_text = "The final image above is the current observation. Return only one compact JSON object with exactly one field: subtask. Return the current executable subtask, the next subtask when the visual window has crossed an internal boundary, and TASK_COMPLETE after visible completion of the whole task. The separate numeric heads provide progress and done; do not output either as text. Do not output a plan, ordinal, scene description, or generation instruction. Determine the result directly from the global instruction and causal images; do not assume any prior symbolic planner state."
        elif is_lingbot_planner:
            completed = (
                "\n".join((f"- {item}" for item in sample.completed_subtasks))
                if sample.completed_subtasks
                else "<EMPTY>"
            )
            state_lines = ["Completed prior segment history:", completed]
            if sample.active_subtask is not None:
                state_lines.extend(
                    ["Current subtask description:", sample.active_subtask]
                )
            state_lines.append(
                "The final image above is the current observation. Return only one compact JSON object with fields in this exact order: done, instruction, generation_instruction, local_scene_description. done=false means execute or continue the returned subtask now; done=true means the observations have crossed a boundary and the returned context is for the next subtask. Do not output a complete plan or ordinal."
            )
            state_text = "\n".join(state_lines)
        elif is_current_subtask:
            state_text = f"The final image above is the current observation. Return exactly {self.INSTRUCTION_TOKEN}<one current subtask>. Do not emit a status action, ordinal, completed history, or complete plan."
        elif is_next_subtask:
            completed = (
                "\n".join((f"- {item}" for item in sample.completed_subtasks))
                if sample.completed_subtasks
                else "<EMPTY>"
            )
            current = sample.active_subtask or "<NONE>"
            state_text = f"Completed subtask history (causal observations only):\n{completed}\nCurrent executable subtask:\n{current}\nThe final image above is the current observation. Return exactly {KEEP}{self.INSTRUCTION_TOKEN}<one subtask> when the returned subtask should be executed or continued now, or {ADVANCE}{self.INSTRUCTION_TOKEN}<one subtask> when the visual state has crossed the current boundary and the returned subtask is the next one. Return {ADVANCE}{self.INSTRUCTION_TOKEN}{TASK_COMPLETE} only when the complete global task is visibly finished. Never emit an ordinal or full plan."
        elif is_bootstrap:
            state_text = f"Planner state: uninitialized; there is no active or completed subtask. The final image above is the initial/current observation. Return exactly {KEEP}{self.INSTRUCTION_TOKEN} followed by the full plan, one line per subtask in the exact format '[0] instruction'. Ordinals must be contiguous from zero; do not include TASK_COMPLETE."
        else:
            terminal = int(sample.active_subtask_idx) == len(action_prompt_plan)
            forward_only = bool(getattr(sample, "planner_forward_only", False))
            if forward_only:
                allowed_actions = (KEEP, ADVANCE)
                if terminal:
                    action_semantics = (
                        f"{KEEP} retains TASK_COMPLETE; {ADVANCE} is invalid."
                    )
                elif int(sample.active_subtask_idx) == len(action_prompt_plan) - 1:
                    action_semantics = f"{KEEP} means CONTINUE; {ADVANCE} means TASK_DONE because the active ordinal is the final executable subtask."
                else:
                    action_semantics = f"{KEEP} means CONTINUE; {ADVANCE} means SUBTASK_DONE and moves to active_idx+1."
            else:
                allowed_actions = PLANNER_ACTIONS
                action_semantics = (
                    f"{KEEP} retains TASK_COMPLETE, {ADVANCE} is invalid at terminal, and {ROLLBACK} moves to the final executable subtask only if the observation has crossed back into it."
                    if terminal
                    else f"{KEEP} retains the current ordinal, {ADVANCE} moves to active_idx+1, and {ROLLBACK} moves to active_idx-1 when the observation has crossed back into the previous subtask."
                )
            completed = (
                format_plan(sample.completed_subtasks)
                if sample.completed_subtasks
                else "<EMPTY>"
            )
            state_text = f"Completed subtask memory (append-only exact plan prefix):\n{completed}\nPlanner active_idx: {sample.active_subtask_idx}\nActive subtask:\n{sample.active_subtask}\nPlanner task_terminal: {str(terminal).lower()}\nThe final image above is the current observation. Return exactly one action token from {allowed_actions}: {action_semantics} Do not regenerate an instruction; the controller obtains the adjacent subtask from the plan."
        content.append({"type": "text", "text": state_text})
        return [{"role": "user", "content": content}]

    def _assistant_prompt_token_ids(self) -> List[int]:
        """Return the template suffix that opens an assistant generation turn."""
        cached = getattr(self, "_cached_assistant_prompt_token_ids", None)
        if cached is not None:
            return cached
        probe = [
            {"role": "user", "content": [{"type": "text", "text": "prefix-probe"}]}
        ]
        template_kwargs = {
            "tokenize": False,
            "add_vision_id": True,
            "enable_thinking": False,
            "fps": 1,
        }
        closed_text = self.processor.apply_chat_template(
            probe, add_generation_prompt=False, **template_kwargs
        )
        generation_text = self.processor.apply_chat_template(
            probe, add_generation_prompt=True, **template_kwargs
        )
        if not generation_text.startswith(closed_text):
            raise ValueError(
                "Chat template generation prompt is not a suffix of the closed user turn"
            )
        assistant_suffix = generation_text[len(closed_text) :]
        tokenizer = self.tokenizer or self.processor.tokenizer
        token_ids = tokenizer.encode(assistant_suffix, add_special_tokens=False)
        if not token_ids:
            raise ValueError(
                "Chat template produced an empty assistant generation prompt"
            )
        self._cached_assistant_prompt_token_ids = token_ids
        return token_ids

    @staticmethod
    def _find_last_subsequence(
        sequence: torch.Tensor, subsequence: List[int], valid_length: int
    ) -> int:
        width = len(subsequence)
        if width == 0 or valid_length < width:
            return -1
        target = torch.tensor(subsequence, dtype=sequence.dtype, device=sequence.device)
        for start in range(valid_length - width, -1, -1):
            if torch.equal(sequence[start : start + width], target):
                return start
        return -1

    @staticmethod
    def _find_first_subsequence(
        sequence: torch.Tensor, subsequence: List[int], valid_length: int
    ) -> int:
        width = len(subsequence)
        if width == 0 or valid_length < width:
            return -1
        target = torch.tensor(subsequence, dtype=sequence.dtype, device=sequence.device)
        for start in range(0, valid_length - width + 1):
            if torch.equal(sequence[start : start + width], target):
                return start
        return -1

    def _make_instruction_context_mask(
        self,
        batch_inputs: Dict[str, torch.Tensor],
        progress_samples: List[ProgressSample],
        *,
        absolute_protocol: bool,
    ) -> torch.BoolTensor:
        """Locate only the global task text without changing the prompt.

        Monitor's prompt protocol predates the TMD integration and should
        remain semantically unchanged.  We therefore derive a stable mask from
        the exact labeled instruction sentence instead of inserting new
        sentinel tokens. Offset mappings identify the task substring inside
        that uniquely labeled sentence.
        """
        input_ids = batch_inputs["input_ids"]
        attention_mask = batch_inputs["attention_mask"]
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Instruction masking requires aligned 2-D ids/mask")
        tokenizer = self.tokenizer or self.processor.tokenizer
        field_label = (
            "Complete task instruction: " if absolute_protocol else "Global task: "
        )
        result = torch.zeros_like(input_ids, dtype=torch.bool)
        for batch_idx, sample in enumerate(progress_samples):
            task = str(sample.trajectory.task)
            if not task:
                raise ValueError("Every sample requires a non-empty instruction")
            valid_positions = torch.nonzero(
                attention_mask[batch_idx].bool(), as_tuple=False
            ).flatten()
            if valid_positions.numel() == 0:
                raise ValueError("Instruction masking received an empty prompt")
            valid_start = int(valid_positions[0].item())
            valid_end = int(valid_positions[-1].item()) + 1
            valid_tokens = input_ids[batch_idx, valid_start:valid_end]
            valid_length = int(valid_tokens.shape[0])
            matched = False
            for leading_space in (" ", ""):
                for trailing_newline in ("\n", ""):
                    sentence = leading_space + field_label + task + trailing_newline
                    encoded = tokenizer(
                        sentence, add_special_tokens=False, return_offsets_mapping=True
                    )
                    sentence_ids = encoded["input_ids"]
                    offsets = encoded.get("offset_mapping")
                    if (
                        not sentence_ids
                        or offsets is None
                        or len(offsets) != len(sentence_ids)
                    ):
                        continue
                    start = self._find_first_subsequence(
                        valid_tokens, list(sentence_ids), valid_length
                    )
                    if start < 0:
                        continue
                    start += valid_start
                    task_start = len(leading_space) + len(field_label)
                    task_end = task_start + len(task)
                    token_mask = [
                        int(offset_end) > task_start and int(offset_start) < task_end
                        for (offset_start, offset_end) in offsets
                    ]
                    if not any(token_mask):
                        raise ValueError(
                            "Tokenizer offsets produced an empty instruction mask"
                        )
                    for offset_idx, selected in enumerate(token_mask):
                        if selected:
                            result[batch_idx, start + offset_idx] = True
                    matched = True
                    break
                if matched:
                    break
            if not matched:
                raise ValueError(
                    f"Could not align complete task instruction with processed input_ids for sample {batch_idx}: {task!r}"
                )
        return result

    @staticmethod
    def _first_distinguishing_subtask_token_ids(
        tokenizer, current_subtask: str, next_subtask: str
    ) -> tuple[int, int] | None:
        """Return the first lexical token that distinguishes adjacent skills.

        Both strings are encoded in the same leading-space context.  Appending
        EOS makes a strict-prefix pair distinguishable without inventing a new
        label.  The returned vocabulary rows are training targets only; they
        are never serialized into the V22 prompt.
        """
        current = str(current_subtask)
        successor = str(next_subtask)
        if current == successor:
            return None
        current_ids = list(tokenizer.encode(" " + current, add_special_tokens=False))
        successor_ids = list(
            tokenizer.encode(" " + successor, add_special_tokens=False)
        )
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None or int(eos_id) < 0:
            raise ValueError(
                "Adjacent-subtask contrastive targets require an EOS token"
            )
        current_ids.append(int(eos_id))
        successor_ids.append(int(eos_id))
        for current_id, successor_id in zip(current_ids, successor_ids):
            if int(current_id) != int(successor_id):
                return (int(current_id), int(successor_id))
        raise RuntimeError(
            "Distinct adjacent subtasks produced no distinguishing token"
        )

    def _collate_adjacent_subtask_contrastive_targets(
        self, progress_samples: List[ProgressSample]
    ) -> Dict[str, torch.Tensor]:
        """Derive history-blind current-vs-next targets from factual plans.

        For every V22 row, ``target_done=false`` selects the current skill and
        ``target_done=true`` selects its adjacent successor.  The same
        current/next pair therefore occurs on both sides of a real boundary,
        so text identity alone cannot solve this objective.  Adjacent
        duplicate strings are skipped because language cannot distinguish
        their ordinal transition; the existing done objective remains valid.
        """
        tokenizer = self.tokenizer or self.processor.tokenizer
        current_ids: List[int] = []
        successor_ids: List[int] = []
        valid: List[bool] = []
        target_next: List[bool] = []
        eos_id = int(tokenizer.eos_token_id)
        for sample in progress_samples:
            if sample.target_done is None or sample.target_subtask_idx is None:
                raise ValueError(
                    "Adjacent-subtask contrastive supervision requires dense causal done and target ordinals"
                )
            choose_next = bool(sample.target_done)
            target_idx = int(sample.target_subtask_idx)
            current_idx = target_idx - int(choose_next)
            plan = list(sample.plan_subtasks)
            if not 0 <= current_idx < len(plan):
                raise ValueError(
                    f"Cannot derive the current adjacent subtask: target_idx={target_idx}, done={choose_next}, plan_length={len(plan)}"
                )
            current = str(plan[current_idx])
            successor = (
                str(plan[current_idx + 1])
                if current_idx + 1 < len(plan)
                else TASK_COMPLETE
            )
            expected_target = successor if choose_next else current
            if str(sample.target_instruction) != expected_target:
                raise ValueError(
                    f"V22 target is not the expected member of its adjacent subtask pair: target={sample.target_instruction!r}, current={current!r}, next={successor!r}, done={choose_next}"
                )
            if (
                sample.active_subtask is not None
                and str(sample.active_subtask) != current
            ):
                raise ValueError(
                    "Factual active subtask disagrees with the target ordinal"
                )
            pair = self._first_distinguishing_subtask_token_ids(
                tokenizer, current, successor
            )
            if pair is None:
                current_ids.append(eos_id)
                successor_ids.append(eos_id)
                valid.append(False)
            else:
                (current_id, successor_id) = pair
                current_ids.append(current_id)
                successor_ids.append(successor_id)
                valid.append(True)
            target_next.append(choose_next)
        return {
            "adjacent_subtask_current_token_id": torch.tensor(
                current_ids, dtype=torch.long
            ),
            "adjacent_subtask_next_token_id": torch.tensor(
                successor_ids, dtype=torch.long
            ),
            "adjacent_subtask_contrastive_valid": torch.tensor(valid, dtype=torch.bool),
            "adjacent_subtask_target_next": torch.tensor(target_next, dtype=torch.bool),
        }

    def _make_completed_history_payload_mask(
        self,
        batch_inputs: Dict[str, torch.Tensor],
        progress_samples: List[ProgressSample],
        suffix_item_counts: Optional[Sequence[int]] = None,
    ) -> torch.BoolTensor:
        """Locate the serialized completed-history values without editing text.

        The global task, prompt header, completion query, images, and assistant
        target are deliberately outside this mask.  This makes completed
        history one optional modality group while retaining vision and the
        global instruction as stable evidence, following structured modality
        masking rather than semantic history deletion.
        """
        input_ids = batch_inputs["input_ids"]
        attention_mask = batch_inputs["attention_mask"]
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Completed-history masking requires aligned 2-D ids/mask")
        tokenizer = self.tokenizer or self.processor.tokenizer
        result = torch.zeros_like(input_ids, dtype=torch.bool)
        header = "Confirmed completed-subtask history (context, not the current-state answer):\n"
        query = "\nSubtask-completion query: "
        if suffix_item_counts is not None and len(suffix_item_counts) != len(
            progress_samples
        ):
            raise ValueError(
                "Completed-history suffix counts do not align with the batch"
            )
        for batch_idx, sample in enumerate(progress_samples):
            history = list(getattr(sample, "completed_subtasks", []) or [])
            if not history:
                if (
                    suffix_item_counts is not None
                    and int(suffix_item_counts[batch_idx]) != 0
                ):
                    raise ValueError(
                        "Cannot hide a suffix from an empty completed history"
                    )
                continue
            suffix_count = (
                len(history)
                if suffix_item_counts is None
                else int(suffix_item_counts[batch_idx])
            )
            if not 0 <= suffix_count <= len(history):
                raise ValueError(
                    f"Completed-history suffix count is out of bounds: count={suffix_count}, history={len(history)}"
                )
            if suffix_count == 0:
                continue
            protocol = getattr(sample, "planner_protocol", None)
            if protocol not in {"dense_causal_planner", "joint_dense_causal_planner"}:
                raise ValueError(
                    "Completed-history attention masking supports only dense causal planner prompts"
                )
            completed_lines = [f"- {item}" for item in history]
            completed = "\n".join(completed_lines)
            retained_prefix = "\n".join(completed_lines[: len(history) - suffix_count])
            suffix_start_in_payload = (
                0 if not retained_prefix else len(retained_prefix) + 1
            )
            valid_positions = torch.nonzero(
                attention_mask[batch_idx].bool(), as_tuple=False
            ).flatten()
            if valid_positions.numel() == 0:
                raise ValueError("Completed-history masking received an empty prompt")
            valid_start = int(valid_positions[0].item())
            valid_end = int(valid_positions[-1].item()) + 1
            valid_tokens = input_ids[batch_idx, valid_start:valid_end]
            valid_length = int(valid_tokens.shape[0])
            matched = False
            for leading_space in ("", " "):
                fragment = leading_space + header + completed + query
                encoded = tokenizer(
                    fragment, add_special_tokens=False, return_offsets_mapping=True
                )
                fragment_ids = encoded["input_ids"]
                offsets = encoded.get("offset_mapping")
                if (
                    not fragment_ids
                    or offsets is None
                    or len(offsets) != len(fragment_ids)
                ):
                    continue
                start = self._find_last_subsequence(
                    valid_tokens, list(fragment_ids), valid_length
                )
                if start < 0:
                    continue
                start += valid_start
                payload_base = len(leading_space) + len(header)
                payload_start = payload_base + suffix_start_in_payload
                payload_end = payload_base + len(completed)
                token_mask = [
                    int(offset_end) > payload_start and int(offset_start) < payload_end
                    for (offset_start, offset_end) in offsets
                ]
                if not any(token_mask):
                    raise ValueError(
                        "Tokenizer offsets produced an empty completed-history mask"
                    )
                for offset_idx, selected in enumerate(token_mask):
                    if selected:
                        result[batch_idx, start + offset_idx] = True
                matched = True
                break
            if not matched:
                raise ValueError(
                    f"Could not align completed-history payload with processed input_ids for sample {batch_idx}: {history!r}"
                )
        return result

    def _make_observation_frame_token_mask(
        self,
        batch_inputs: Dict[str, torch.Tensor],
        progress_samples: List[ProgressSample],
    ) -> Optional[torch.BoolTensor]:
        """Map fixed-layout invalid image slots onto their multimodal tokens."""
        input_ids = batch_inputs["input_ids"]
        attention_mask = batch_inputs["attention_mask"]
        tokenizer = self.tokenizer or self.processor.tokenizer
        start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        invalid_id = getattr(tokenizer, "unk_token_id", None)
        if any(
            (
                value is None or value < 0 or value == invalid_id
                for value in (start_id, end_id)
            )
        ):
            raise ValueError("Tokenizer is missing Qwen vision boundary tokens")
        result = torch.zeros_like(input_ids, dtype=torch.bool)
        any_layout = False
        progress_id = tokenizer.convert_tokens_to_ids("<|prog_token|>")
        state_id = tokenizer.convert_tokens_to_ids(self.ROBOT_STATE_TOKEN)
        for row, sample in enumerate(progress_samples):
            metadata = getattr(sample.trajectory, "metadata", None) or {}
            raw_valid = metadata.get("frame_valid_mask")
            if raw_valid is None:
                continue
            any_layout = True
            valid = [bool(value) for value in raw_valid]
            frame_count = int(sample.trajectory.frames.shape[0])
            if len(valid) != frame_count:
                raise ValueError(
                    "frame_valid_mask must align with fixed observation slots"
                )
            row_valid = attention_mask[row].bool()
            starts = (
                torch.nonzero(input_ids[row].eq(start_id) & row_valid, as_tuple=False)
                .flatten()
                .tolist()
            )
            ends = (
                torch.nonzero(input_ids[row].eq(end_id) & row_valid, as_tuple=False)
                .flatten()
                .tolist()
            )
            if len(starts) != frame_count or len(ends) != frame_count:
                raise ValueError(
                    f"Could not align every fixed image slot with its vision tokens: starts={len(starts)}, ends={len(ends)}, frames={frame_count}"
                )
            for slot, (start, end) in enumerate(zip(starts, ends)):
                if end < start:
                    raise ValueError("Malformed vision token span")
                if not valid[slot]:
                    result[row, start : end + 1] = True
            progress_slots = self._progress_supervision_slots(sample, frame_count)
            progress_positions = (
                torch.nonzero(
                    input_ids[row].eq(progress_id) & row_valid, as_tuple=False
                )
                .flatten()
                .tolist()
            )
            if len(progress_positions) != len(progress_slots):
                raise ValueError("Progress tokens do not align with frame slots")
            for slot, position in zip(progress_slots, progress_positions):
                if not valid[slot]:
                    result[row, position] = True
            if getattr(sample.trajectory, "robot_states", None) is not None:
                state_positions = (
                    torch.nonzero(
                        input_ids[row].eq(state_id) & row_valid, as_tuple=False
                    )
                    .flatten()
                    .tolist()
                )
                if len(state_positions) != frame_count:
                    raise ValueError("Robot-state tokens do not align with image slots")
                for slot, position in enumerate(state_positions):
                    if not valid[slot]:
                        result[row, position] = True
        if not any_layout:
            return None
        if torch.any(result & ~attention_mask.bool()):
            raise ValueError("Observation mask overlaps processor padding")
        return result

    def _apply_completed_history_attention_mask(
        self,
        batch_inputs: Dict[str, torch.Tensor],
        progress_samples: List[ProgressSample],
    ) -> None:
        """Mark one stochastic single-forward history visibility mask.

        Keep the processor's two-dimensional ``attention_mask`` unchanged.
        Qwen3-VL also interprets that tensor as the valid-token mask when it
        constructs multimodal RoPE coordinates.  Introducing internal zeros
        here would therefore hide the history *and* compress every later
        token's position.  The model consumes the separate boolean token mask
        only after it has constructed position ids from this clean validity
        mask, so the intervention changes visibility and nothing else.
        """
        attention_mask = batch_inputs["attention_mask"]
        eligible = torch.tensor(
            [
                bool(list(getattr(sample, "completed_subtasks", []) or []))
                for sample in progress_samples
            ],
            device=attention_mask.device,
            dtype=torch.bool,
        )
        ratio = self.completed_history_attention_mask_ratio
        if self.inference or ratio <= 0.0:
            triggered = torch.zeros_like(eligible)
        elif ratio >= 1.0:
            triggered = eligible.clone()
        else:
            triggered = (
                torch.rand(eligible.shape, device=eligible.device) < ratio
            ) & eligible
        masked_item_counts = torch.zeros_like(eligible, dtype=torch.long)
        max_items = int(getattr(self, "completed_history_attention_mask_max_items", 0))
        if max_items < 0:
            raise ValueError(
                "completed_history_attention_mask_max_items must be non-negative"
            )
        for batch_idx in torch.nonzero(triggered, as_tuple=False).flatten().tolist():
            history_length = len(
                list(
                    getattr(progress_samples[int(batch_idx)], "completed_subtasks", [])
                    or []
                )
            )
            cap = history_length if max_items == 0 else min(history_length, max_items)
            if max_items == 0:
                masked_item_counts[batch_idx] = history_length
            else:
                masked_item_counts[batch_idx] = torch.randint(
                    1, cap + 1, (), device=eligible.device
                )
        applied_mask = self._make_completed_history_payload_mask(
            batch_inputs,
            progress_samples,
            suffix_item_counts=masked_item_counts.tolist(),
        )
        if not applied_mask.any(dim=1).eq(triggered).all():
            raise ValueError(
                "Completed-history suffix mask does not match triggered rows"
            )
        labels = batch_inputs.get("labels")
        if labels is not None and torch.any(applied_mask & labels.ne(-100)):
            raise ValueError(
                "Completed-history visibility mask overlaps assistant targets"
            )
        instruction_mask = batch_inputs.get("instruction_context_mask")
        if instruction_mask is not None and torch.any(
            applied_mask & instruction_mask.bool()
        ):
            raise ValueError(
                "Completed-history visibility mask overlaps the global instruction"
            )
        original_attention = batch_inputs["attention_mask"]
        if torch.any(applied_mask & ~original_attention.bool()):
            raise ValueError(
                "Completed-history visibility mask overlaps existing padding"
            )
        batch_inputs["completed_history_mask_eligible"] = eligible
        batch_inputs["completed_history_mask_triggered"] = triggered
        batch_inputs["completed_history_masked_item_count"] = masked_item_counts
        batch_inputs["completed_history_attention_token_mask"] = applied_mask

    def _make_assistant_labels(
        self,
        full_inputs: Dict[str, torch.Tensor],
        prefix_inputs: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Mask the prompt without processing all eight images a second time.

        ``prefix_inputs`` remains a validation/reference path for tests and
        non-Qwen callers. The normal path locates the final assistant-turn
        template marker in the already processed full sequence.
        """
        labels = full_inputs["input_ids"].clone()
        full_attention = full_inputs["attention_mask"]
        full_ids = full_inputs["input_ids"]
        assistant_prompt_ids = (
            None if prefix_inputs is not None else self._assistant_prompt_token_ids()
        )
        for batch_idx in range(full_ids.shape[0]):
            full_len = int(full_attention[batch_idx].sum().item())
            if prefix_inputs is not None:
                prefix_len = int(
                    prefix_inputs["attention_mask"][batch_idx].sum().item()
                )
                prefix_ids = prefix_inputs["input_ids"]
                if not torch.equal(
                    full_ids[batch_idx, :prefix_len], prefix_ids[batch_idx, :prefix_len]
                ):
                    raise ValueError(
                        "Prompt-only and full-conversation token prefixes differ; refusing unsafe label mask"
                    )
            else:
                prompt_start = self._find_last_subsequence(
                    full_ids[batch_idx], assistant_prompt_ids, full_len
                )
                if prompt_start < 0:
                    raise ValueError(
                        "Could not locate the assistant generation prompt in full input_ids"
                    )
                prefix_len = prompt_start + len(assistant_prompt_ids)
            if prefix_len >= full_len:
                raise ValueError(
                    "Assistant target was not appended after the generation prompt"
                )
            labels[batch_idx, :prefix_len] = -100
            labels[batch_idx, full_len:] = -100
        return labels

    def _make_field_masks(
        self, labels: torch.Tensor, instruction_payload: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Identify the action target and optional instruction payload.

        Masks share the unshifted label layout.  The model shifts them together
        with labels, so field losses cannot be diluted by prompt or template
        tokens.  The instruction mask includes its marker and end-of-turn token
        to keep free-running generation structurally well formed.
        """
        tokenizer = self.tokenizer or self.processor.tokenizer
        action_ids = []
        for action in PLANNER_ACTIONS:
            token_ids = tokenizer.encode(action, add_special_tokens=False)
            if len(token_ids) != 1:
                raise ValueError(
                    f"Planner action {action!r} must be one tokenizer token"
                )
            action_ids.append(token_ids[0])
        instruction_id = tokenizer.convert_tokens_to_ids(self.INSTRUCTION_TOKEN)
        invalid_id = getattr(tokenizer, "unk_token_id", None)
        for token, token_id in ((self.INSTRUCTION_TOKEN, instruction_id),):
            if token_id is None or token_id < 0 or token_id == invalid_id:
                raise ValueError(f"Tokenizer is missing required subtask token {token}")
        action_mask = torch.zeros_like(labels, dtype=torch.bool)
        instruction_mask = torch.zeros_like(labels, dtype=torch.bool)
        for batch_idx in range(labels.shape[0]):
            supervised_positions = torch.nonzero(
                labels[batch_idx].ne(-100), as_tuple=False
            ).flatten()
            if supervised_positions.numel() == 0:
                raise ValueError("Assistant target has no supervised tokens")
            action_position = int(supervised_positions[0].item())
            if int(labels[batch_idx, action_position].item()) not in action_ids:
                raise ValueError(
                    "The first assistant target must be an atomic planner action"
                )
            action_mask[batch_idx, action_position] = True
            marker_positions = torch.nonzero(
                labels[batch_idx].eq(instruction_id), as_tuple=False
            ).flatten()
            if bool(instruction_payload[batch_idx]):
                if marker_positions.numel() != 1:
                    raise ValueError(
                        "Language-bearing action target must contain exactly one instruction marker"
                    )
                marker_pos = int(marker_positions.item())
                if action_position >= marker_pos:
                    raise ValueError("Action token must precede the plan marker")
                instruction_mask[batch_idx, marker_pos:] = labels[
                    batch_idx, marker_pos:
                ].ne(-100)
            elif marker_positions.numel() != 0:
                raise ValueError(
                    "Action-only planner targets must contain only one action token"
                )
        return (action_mask, instruction_mask)

    def _make_instruction_only_mask(self, labels: torch.Tensor) -> torch.BoolTensor:
        """Supervise exactly one marker-prefixed current-subtask payload."""
        tokenizer = self.tokenizer or self.processor.tokenizer
        instruction_id = tokenizer.convert_tokens_to_ids(self.INSTRUCTION_TOKEN)
        invalid_id = getattr(tokenizer, "unk_token_id", None)
        if instruction_id is None or instruction_id < 0 or instruction_id == invalid_id:
            raise ValueError(
                f"Tokenizer is missing required subtask token {self.INSTRUCTION_TOKEN}"
            )
        instruction_mask = torch.zeros_like(labels, dtype=torch.bool)
        for batch_idx in range(labels.shape[0]):
            supervised_positions = torch.nonzero(
                labels[batch_idx].ne(-100), as_tuple=False
            ).flatten()
            marker_positions = torch.nonzero(
                labels[batch_idx].eq(instruction_id), as_tuple=False
            ).flatten()
            if supervised_positions.numel() == 0 or marker_positions.numel() != 1:
                raise ValueError(
                    "current_subtask target must contain exactly one instruction marker"
                )
            marker_position = int(marker_positions.item())
            if int(supervised_positions[0].item()) != marker_position:
                raise ValueError(
                    "current_subtask target must start with the instruction marker"
                )
            instruction_mask[batch_idx, marker_position:] = labels[
                batch_idx, marker_position:
            ].ne(-100)
        return instruction_mask

    def _make_compact_json_field_masks(
        self, labels: torch.Tensor, samples: List[ProgressSample]
    ) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.BoolTensor]:
        """Align canonical compact JSON plus its done and subtask values.

        Offsets come from the exact assistant target, then the exact target
        token sequence is located inside the chat-template labels.  This keeps
        metrics field-specific without inserting a hidden marker into the
        deployment JSON or supervising chat-template suffix tokens.
        """
        if labels.shape[0] != len(samples):
            raise ValueError("Compact mask construction requires one sample per row")
        tokenizer = self.tokenizer or self.processor.tokenizer
        json_mask = torch.zeros_like(labels, dtype=torch.bool)
        done_mask = torch.zeros_like(labels, dtype=torch.bool)
        subtask_mask = torch.zeros_like(labels, dtype=torch.bool)

        def encode_with_fields(target: str):
            encoded = tokenizer(
                target, add_special_tokens=False, return_offsets_mapping=True
            )
            token_ids = list(encoded["input_ids"])
            offsets = encoded.get("offset_mapping")
            if not token_ids or offsets is None or len(offsets) != len(token_ids):
                raise ValueError("Compact JSON tokenizer must return aligned offsets")
            done_indices = []
            if target.startswith('{"done":'):
                done_start = len('{"done":')
                done_end = target.index(',"subtask":')
                done_indices = [
                    index
                    for (index, (start, end)) in enumerate(offsets)
                    if int(end) > done_start and int(start) < done_end
                ]
                if not done_indices:
                    raise ValueError(
                        "Joint compact JSON requires a non-empty done value span"
                    )
            if '"current_subtask":"' in target:
                subtask_marker = '"current_subtask":"'
                subtask_start = target.index(subtask_marker) + len(subtask_marker)
                subtask_end = target.index('","memory_update":', subtask_start)
            else:
                subtask_marker = '"subtask":"'
                subtask_start = target.index(subtask_marker) + len(subtask_marker)
                subtask_end = target.rindex('"}')
            subtask_indices = [
                index
                for (index, (start, end)) in enumerate(offsets)
                if int(end) > subtask_start and int(start) < subtask_end
            ]
            if not subtask_indices:
                raise ValueError("Compact JSON requires a non-empty subtask token span")
            return (token_ids, done_indices, subtask_indices)

        for batch_idx, sample in enumerate(samples):
            target = self._assistant_target(sample)
            (target_ids, done_indices, subtask_indices) = encode_with_fields(target)
            supervised_positions = torch.nonzero(
                labels[batch_idx].ne(-100), as_tuple=False
            ).flatten()
            supervised_ids = labels[batch_idx, supervised_positions]
            target_start = self._find_first_subsequence(
                supervised_ids, target_ids, int(supervised_ids.numel())
            )
            if target_start < 0:
                raise ValueError(
                    "Could not align compact JSON target inside assistant labels"
                )
            target_positions = supervised_positions[
                target_start : target_start + len(target_ids)
            ]
            json_mask[batch_idx, target_positions] = True
            if done_indices:
                done_mask[batch_idx, target_positions[done_indices]] = True
            subtask_mask[batch_idx, target_positions[subtask_indices]] = True
        return (json_mask, done_mask, subtask_mask)

    def _make_absolute_field_masks(
        self, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split absolute NTP into ordinal, current-subtask, and plan fields."""
        tokenizer = self.tokenizer or self.processor.tokenizer
        instruction_id = tokenizer.convert_tokens_to_ids(self.INSTRUCTION_TOKEN)
        plan_id = tokenizer.convert_tokens_to_ids(self.PLAN_TOKEN)
        invalid_id = getattr(tokenizer, "unk_token_id", None)
        for token, token_id in (
            (self.INSTRUCTION_TOKEN, instruction_id),
            (self.PLAN_TOKEN, plan_id),
        ):
            if token_id is None or token_id < 0 or token_id == invalid_id:
                raise ValueError(f"Tokenizer is missing required subtask token {token}")
        target_mask = labels.ne(-100)
        state_mask = torch.zeros_like(labels, dtype=torch.bool)
        current_mask = torch.zeros_like(labels, dtype=torch.bool)
        plan_mask = torch.zeros_like(labels, dtype=torch.bool)
        for batch_idx in range(labels.shape[0]):
            instruction_positions = torch.nonzero(
                labels[batch_idx].eq(instruction_id), as_tuple=False
            ).flatten()
            plan_positions = torch.nonzero(
                labels[batch_idx].eq(plan_id), as_tuple=False
            ).flatten()
            if instruction_positions.numel() != 1:
                raise ValueError(
                    "Absolute-ordinal target must contain exactly one instruction marker"
                )
            if plan_positions.numel() != 1:
                raise ValueError(
                    "Absolute-ordinal target must contain exactly one plan marker"
                )
            instruction_marker = int(instruction_positions.item())
            plan_marker = int(plan_positions.item())
            supervised = torch.nonzero(target_mask[batch_idx], as_tuple=False).flatten()
            if (
                supervised.numel() == 0
                or int(supervised[0]) >= instruction_marker
                or instruction_marker >= plan_marker
            ):
                raise ValueError(
                    "Absolute target must start with active_idx before the marker"
                )
            state_mask[batch_idx, int(supervised[0]) : instruction_marker] = True
            current_mask[batch_idx, instruction_marker:plan_marker] = target_mask[
                batch_idx, instruction_marker:plan_marker
            ]
            plan_mask[batch_idx, plan_marker:] = target_mask[batch_idx, plan_marker:]
        return (target_mask, state_mask, current_mask, plan_mask)

    def _process_progress_batch(
        self, progress_samples: List[ProgressSample]
    ) -> Dict[str, torch.Tensor]:
        protocols = {
            getattr(sample, "planner_protocol", "action") for sample in progress_samples
        }
        if len(protocols) != 1:
            raise ValueError("A subtask batch cannot mix planner protocols")
        state_presence = [
            getattr(sample.trajectory, "robot_states", None) is not None
            for sample in progress_samples
        ]
        if any(state_presence) and (not all(state_presence)):
            raise ValueError(
                "A subtask batch cannot mix state-aware and state-free samples"
            )
        state_aware = bool(state_presence and state_presence[0])
        absolute_protocol = protocols == {"absolute_ordinal"}
        next_subtask_protocol = protocols == {"next_subtask"}
        current_subtask_protocol = protocols == {"current_subtask"}
        lingbot_planner_protocol = protocols == {"lingbot_planner"}
        compact_planner_protocol = protocols == {"compact_planner"}
        causal_planner_protocol = protocols in (
            {"causal_planner"},
            {"dense_causal_planner"},
            {"joint_dense_causal_planner"},
            {"cortex_progress_planner"},
        )
        user_messages = [
            self._build_user_message(sample) for sample in progress_samples
        ]
        if self.inference:
            batch_inputs = self._process_conversation(
                user_messages, add_generation_prompt=True
            )
            if (
                causal_planner_protocol
                and getattr(self, "causal_done_token_position", "user_query")
                == "assistant_prefix"
            ):
                if protocols != {"dense_causal_planner"}:
                    raise ValueError(
                        "Assistant-prefix inference requires a homogeneous dense_causal_planner batch"
                    )
                self._relocate_done_token_to_assistant_prefix(batch_inputs)
        else:
            full_messages = []
            for user_message, sample in zip(user_messages, progress_samples):
                full_messages.append(
                    user_message
                    + [
                        {
                            "role": "assistant",
                            "content": self._assistant_content(sample),
                        }
                    ]
                )
            batch_inputs = self._process_conversation(
                full_messages, add_generation_prompt=False
            )
            if (
                causal_planner_protocol
                and getattr(self, "causal_done_token_position", "user_query")
                == "assistant_prefix"
            ):
                if protocols != {"dense_causal_planner"}:
                    raise ValueError(
                        "Assistant-prefix training requires a homogeneous dense_causal_planner batch"
                    )
                self._relocate_done_token_to_assistant_prefix(batch_inputs)
            batch_inputs["labels"] = self._make_assistant_labels(batch_inputs)
            if absolute_protocol:
                (
                    supervised_mask,
                    state_token_mask,
                    instruction_token_mask,
                    plan_token_mask,
                ) = self._make_absolute_field_masks(batch_inputs["labels"])
                action_token_mask = torch.zeros_like(supervised_mask, dtype=torch.bool)
                batch_inputs["state_token_mask"] = state_token_mask
                batch_inputs["plan_token_mask"] = plan_token_mask
            elif current_subtask_protocol:
                instruction_token_mask = self._make_instruction_only_mask(
                    batch_inputs["labels"]
                )
                action_token_mask = torch.zeros_like(
                    instruction_token_mask, dtype=torch.bool
                )
                supervised_mask = instruction_token_mask
            elif compact_planner_protocol or causal_planner_protocol:
                (
                    compact_json_token_mask,
                    compact_done_token_mask,
                    compact_subtask_token_mask,
                ) = self._make_compact_json_field_masks(
                    batch_inputs["labels"], progress_samples
                )
                if causal_planner_protocol:
                    language_rows = torch.tensor(
                        [
                            bool(sample.language_supervision)
                            for sample in progress_samples
                        ],
                        dtype=torch.bool,
                    ).unsqueeze(1)
                    compact_json_token_mask &= language_rows
                    compact_done_token_mask &= language_rows
                    compact_subtask_token_mask &= language_rows
                if (
                    self.use_numeric_done_as_language_token
                    or self.use_joint_done_log_opinion_pool
                ):
                    if protocols != {"joint_dense_causal_planner"}:
                        raise ValueError(
                            "Numeric-done language sharing requires the joint dense causal planner JSON contract"
                        )
                    if not torch.equal(
                        compact_done_token_mask.any(dim=1), language_rows.flatten()
                    ):
                        raise ValueError(
                            "Every language-supervised shared-done row must contain one joint-JSON boolean value"
                        )
                    compact_json_token_mask &= ~compact_done_token_mask
                instruction_token_mask = compact_json_token_mask
                action_token_mask = torch.zeros_like(
                    instruction_token_mask, dtype=torch.bool
                )
                supervised_mask = instruction_token_mask
                batch_inputs["compact_subtask_token_mask"] = compact_subtask_token_mask
                batch_inputs["compact_done_token_mask"] = compact_done_token_mask
            elif lingbot_planner_protocol:
                instruction_token_mask = batch_inputs["labels"].ne(-100)
                action_token_mask = torch.zeros_like(
                    instruction_token_mask, dtype=torch.bool
                )
                supervised_mask = instruction_token_mask
            else:
                instruction_payload = torch.tensor(
                    [
                        next_subtask_protocol or bool(sample.planner_bootstrap)
                        for sample in progress_samples
                    ],
                    dtype=torch.bool,
                )
                (action_token_mask, instruction_token_mask) = self._make_field_masks(
                    batch_inputs["labels"], instruction_payload
                )
                supervised_mask = action_token_mask | instruction_token_mask
            batch_inputs["labels"] = batch_inputs["labels"].masked_fill(
                ~supervised_mask, -100
            )
            batch_inputs["action_token_mask"] = action_token_mask
            batch_inputs["instruction_token_mask"] = instruction_token_mask
        if causal_planner_protocol:
            tokenizer = self.tokenizer or self.processor.tokenizer
            done_token_id = tokenizer.convert_tokens_to_ids(self.DONE_TOKEN)
            invalid_id = getattr(tokenizer, "unk_token_id", None)
            if (
                done_token_id is None
                or done_token_id < 0
                or done_token_id == invalid_id
            ):
                raise ValueError(
                    f"Tokenizer is missing required token {self.DONE_TOKEN}"
                )
            done_counts = batch_inputs["input_ids"].eq(done_token_id).sum(dim=1)
            if not torch.all(done_counts.eq(1)):
                raise ValueError(
                    f"Every causal_planner prompt must contain exactly one {self.DONE_TOKEN}; got {done_counts.tolist()}"
                )
            if (
                getattr(self, "causal_done_token_position", "user_query")
                == "assistant_prefix"
            ):
                done_positions = (
                    batch_inputs["input_ids"]
                    .eq(done_token_id)
                    .to(dtype=torch.long)
                    .argmax(dim=1)
                )
                if self.inference:
                    valid_lengths = (
                        batch_inputs["attention_mask"].to(dtype=torch.long).sum(dim=1)
                    )
                    if not torch.equal(done_positions, valid_lengths - 1):
                        raise ValueError(
                            "Assistant-prefix done must be the final inference prefill token"
                        )
                else:
                    labels = batch_inputs["labels"]
                    rows = torch.arange(labels.shape[0])
                    if torch.any(labels[rows, done_positions].ne(-100)):
                        raise ValueError(
                            "Assistant-prefix done marker must never be an NTP label"
                        )
                    first_targets = labels.ne(-100).to(dtype=torch.long).argmax(dim=1)
                    if not torch.equal(first_targets, done_positions + 1):
                        raise ValueError(
                            "The first compact-JSON target must immediately follow the assistant-prefix done marker"
                        )
            use_visual_grounding = bool(
                getattr(self, "use_visual_subtask_grounding_token", False)
            )
            if use_visual_grounding:
                ground_token_id = tokenizer.convert_tokens_to_ids(
                    self.VISUAL_SUBTASK_GROUND_TOKEN
                )
                if (
                    ground_token_id is None
                    or ground_token_id < 0
                    or ground_token_id == invalid_id
                ):
                    raise ValueError(
                        "Tokenizer is missing the visual-subtask grounding token"
                    )
                ground_counts = batch_inputs["input_ids"].eq(ground_token_id).sum(dim=1)
                if not torch.all(ground_counts.eq(1)):
                    raise ValueError(
                        f"Every grounded causal prompt must contain exactly one visual-subtask marker; got {ground_counts.tolist()}"
                    )
        batch_inputs["instruction_context_mask"] = self._make_instruction_context_mask(
            batch_inputs, progress_samples, absolute_protocol=absolute_protocol
        )
        target_progress = pad_list_to_max(
            [sample.trajectory.target_progress for sample in progress_samples]
        )
        if target_progress is None:
            raise ValueError("Subtask progress samples require target_progress")
        progress_counts = [
            len(sample.trajectory.target_progress) for sample in progress_samples
        ]
        max_progress_count = max(progress_counts)
        if target_progress.shape[1] != max_progress_count or max_progress_count > 8:
            raise ValueError(
                f"Expected at most 8 padded progress labels, got shape {tuple(target_progress.shape)}"
            )
        padding_mask = torch.zeros(
            (len(progress_samples), max_progress_count), dtype=torch.float32
        )
        predict_last_frame_mask = torch.zeros_like(padding_mask)
        for row, count in enumerate(progress_counts):
            padding_mask[row, :count] = 1.0
            raw_predict_mask = getattr(
                progress_samples[row].trajectory, "predict_last_frame_mask", None
            )
            values = (
                [1.0] * count
                if raw_predict_mask is None
                else [float(value) for value in raw_predict_mask]
            )
            if len(values) != count or any(
                (value not in {0.0, 1.0} for value in values)
            ):
                raise ValueError(
                    "predict_last_frame_mask must be a binary mask aligned with progress targets"
                )
            if not any(values):
                raise ValueError("Every progress sample needs one valid target")
            predict_last_frame_mask[row, :count] = torch.tensor(values)
        observation_counts = [
            int(sample.trajectory.frames.shape[0]) for sample in progress_samples
        ]
        if any((not 1 <= count <= 11 for count in observation_counts)):
            raise ValueError(
                f"Expected one to eleven observations, got {observation_counts}"
            )
        max_observation_count = max(observation_counts)
        if state_aware:
            robot_states = torch.zeros(
                (len(progress_samples), max_observation_count, ROBOT_STATE_DIM),
                dtype=torch.float32,
            )
            robot_state_mask = torch.zeros(
                (len(progress_samples), max_observation_count), dtype=torch.bool
            )
            for row, (sample, observation_count) in enumerate(
                zip(progress_samples, observation_counts)
            ):
                validate_robot_state_schema(sample.trajectory.robot_state_schema)
                values = torch.as_tensor(
                    sample.trajectory.robot_states, dtype=torch.float32
                )
                if values.shape != (observation_count, ROBOT_STATE_DIM):
                    raise ValueError(
                        f"robot state/image count mismatch during collation: states={tuple(values.shape)}, frames={observation_count}"
                    )
                if not torch.isfinite(values).all():
                    raise ValueError("robot_states contains non-finite values")
                robot_states[row, :observation_count] = values
                robot_state_mask[row, :observation_count] = True
            tokenizer = self.tokenizer or self.processor.tokenizer
            state_token_id = tokenizer.convert_tokens_to_ids(self.ROBOT_STATE_TOKEN)
            progress_token_id = tokenizer.convert_tokens_to_ids("<|prog_token|>")
            for row, (sample, observation_count, progress_count) in enumerate(
                zip(progress_samples, observation_counts, progress_counts)
            ):
                state_positions = torch.nonzero(
                    batch_inputs["input_ids"][row].eq(state_token_id), as_tuple=False
                ).flatten()
                progress_positions = torch.nonzero(
                    batch_inputs["input_ids"][row].eq(progress_token_id), as_tuple=False
                ).flatten()
                if (
                    state_positions.numel() != observation_count
                    or progress_positions.numel() != progress_count
                    or (
                        not torch.equal(
                            state_positions[
                                self._progress_supervision_slots(
                                    sample, observation_count
                                )
                            ]
                            + 1,
                            progress_positions,
                        )
                    )
                ):
                    raise ValueError(
                        "Prompt contract requires one state per image and progress tokens at the configured observation slots"
                    )
            batch_inputs["robot_states"] = robot_states
            batch_inputs["robot_state_mask"] = robot_state_mask
        padded_progress_ordinals = []
        for sample, count in zip(progress_samples, progress_counts):
            values = (
                list(sample.trajectory.progress_subtask_indices)
                if sample.trajectory.progress_subtask_indices is not None
                else [-1] * count
            )
            if len(values) != count:
                raise ValueError(
                    "progress_subtask_indices must align with progress targets"
                )
            padded_progress_ordinals.append(
                values + [-1] * (max_progress_count - count)
            )
        progress_target_spaces = [
            str(
                (getattr(sample.trajectory, "metadata", None) or {}).get(
                    "progress_target_space", "local"
                )
            ).lower()
            for sample in progress_samples
        ]
        if any((space not in {"local", "global"} for space in progress_target_spaces)):
            raise ValueError("Progress target space must be local or global")
        conditioned_progress_rows = []
        conditioned_progress_masks = []
        for sample in progress_samples:
            metadata = getattr(sample.trajectory, "metadata", None) or {}
            raw_target = metadata.get("conditioned_subtask_progress_c51")
            raw_mask = bool(metadata.get("conditioned_subtask_progress_mask", False))
            if causal_planner_protocol and raw_target is None:
                if not self.inference:
                    raise ValueError(
                        "Causal planner training samples require a conditioned-subtask progress target"
                    )
                inferred_bins = (
                    int(target_progress.shape[-1]) if target_progress.ndim == 3 else 1
                )
                raw_target = [1.0] + [0.0] * (inferred_bins - 1)
                raw_mask = False
            if raw_target is None:
                raw_target = [1.0]
            conditioned_progress_rows.append(
                torch.as_tensor(raw_target, dtype=torch.float32)
            )
            conditioned_progress_masks.append(raw_mask)
        conditioned_progress_bins = {
            int(row.numel()) for row in conditioned_progress_rows
        }
        if len(conditioned_progress_bins) != 1:
            raise ValueError(
                "Conditioned-subtask C51 targets must use one shared bin count"
            )
        target_conditioned_subtask_progress = torch.stack(
            conditioned_progress_rows, dim=0
        ).unsqueeze(1)
        if causal_planner_protocol and (
            not torch.allclose(
                target_conditioned_subtask_progress.sum(dim=-1),
                torch.ones(
                    target_conditioned_subtask_progress.shape[:2],
                    dtype=target_conditioned_subtask_progress.dtype,
                ),
                atol=0.0001,
            )
        ):
            raise ValueError("Every conditioned-subtask C51 target must have unit mass")
        batch_size = len(progress_samples)
        batch_inputs.update(
            {
                "sample_type": ["progress"] * batch_size,
                "target_progress": target_progress,
                "padding_mask": padding_mask,
                "target_progress_mask": torch.ones(batch_size, dtype=torch.float32),
                "target_conditioned_subtask_progress": target_conditioned_subtask_progress,
                "target_conditioned_subtask_progress_mask": torch.tensor(
                    conditioned_progress_masks, dtype=torch.float32
                ).unsqueeze(-1),
                "predict_last_frame_mask": predict_last_frame_mask,
                "task": [sample.trajectory.task for sample in progress_samples],
                "metadata": [sample.trajectory.metadata for sample in progress_samples],
                "data_source": [
                    sample.trajectory.data_source for sample in progress_samples
                ],
                "data_gen_strategy": [
                    sample.data_gen_strategy for sample in progress_samples
                ],
                "temporal_strategy_id": torch.tensor(
                    [
                        self.TEMPORAL_STRATEGY_IDS[sample.data_gen_strategy]
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "resample_attempts": [
                    sample.resample_attempts for sample in progress_samples
                ],
                "target_action_id": torch.tensor(
                    [
                        self.ACTION_TO_ID[sample.target_action]
                        if sample.target_action in self.ACTION_TO_ID
                        else -1
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "target_done": torch.tensor(
                    [
                        bool(sample.target_done)
                        if sample.target_done is not None
                        else sample.target_action == ADVANCE
                        for sample in progress_samples
                    ],
                    dtype=torch.bool,
                ),
                "target_task_done": torch.tensor(
                    [
                        sample.target_action == ADVANCE
                        and (
                            sample.target_instruction == TASK_COMPLETE
                            or (
                                sample.active_subtask_idx is not None
                                and int(sample.active_subtask_idx)
                                == len(sample.plan_subtasks) - 1
                            )
                        )
                        for sample in progress_samples
                    ],
                    dtype=torch.bool,
                ),
                "target_instruction": [
                    sample.target_instruction for sample in progress_samples
                ],
                "language_supervision": torch.tensor(
                    [bool(sample.language_supervision) for sample in progress_samples],
                    dtype=torch.bool,
                ),
                "target_generation_instruction": [
                    sample.target_generation_instruction for sample in progress_samples
                ],
                "target_local_scene_description": [
                    sample.target_local_scene_description for sample in progress_samples
                ],
                "target_subtask_idx": torch.tensor(
                    [
                        int(sample.target_subtask_idx)
                        if sample.target_subtask_idx is not None
                        else -1
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "active_subtask_idx": torch.tensor(
                    [
                        int(sample.active_subtask_idx)
                        if sample.active_subtask_idx is not None
                        else -1
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "num_subtasks": torch.tensor(
                    [
                        int(sample.trajectory.num_subtasks)
                        if sample.trajectory.num_subtasks is not None
                        else len(sample.plan_subtasks)
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "progress_subtask_indices": torch.tensor(
                    padded_progress_ordinals, dtype=torch.long
                ),
                "progress_target_is_global": torch.tensor(
                    [space == "global" for space in progress_target_spaces],
                    dtype=torch.bool,
                ),
                "sample_role": [sample.sample_role for sample in progress_samples],
                "sample_role_id": torch.tensor(
                    [
                        self.SAMPLE_ROLE_IDS[sample.sample_role]
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "planner_protocol_id": torch.tensor(
                    [
                        {
                            "action": 0,
                            "absolute_ordinal": 1,
                            "next_subtask": 2,
                            "current_subtask": 3,
                            "lingbot_planner": 4,
                            "compact_planner": 5,
                            "causal_planner": 6,
                            "dense_causal_planner": 6,
                            "joint_dense_causal_planner": 6,
                            "cortex_progress_planner": 6,
                        }[getattr(sample, "planner_protocol", "action")]
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "planner_plan_frozen": torch.tensor(
                    [
                        bool(getattr(sample, "planner_plan_frozen", True))
                        for sample in progress_samples
                    ],
                    dtype=torch.bool,
                ),
                "planner_forward_only": torch.tensor(
                    [
                        bool(getattr(sample, "planner_forward_only", False))
                        for sample in progress_samples
                    ],
                    dtype=torch.bool,
                ),
                "query_frame_idx": torch.tensor(
                    [int(sample.query_frame_idx) for sample in progress_samples],
                    dtype=torch.long,
                ),
                "planner_bootstrap": torch.tensor(
                    [bool(sample.planner_bootstrap) for sample in progress_samples],
                    dtype=torch.bool,
                ),
                "event_group_id": torch.tensor(
                    [int(sample.event_group_id) for sample in progress_samples],
                    dtype=torch.long,
                ),
                "event_target_action_id": torch.tensor(
                    [
                        self.ACTION_TO_ID[sample.event_target_action]
                        if sample.event_target_action in self.ACTION_TO_ID
                        else self.ACTION_TO_ID[sample.target_action]
                        if sample.target_action in self.ACTION_TO_ID
                        else -1
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "event_supervision_weight": torch.tensor(
                    [
                        float(sample.event_supervision_weight)
                        for sample in progress_samples
                    ],
                    dtype=torch.float32,
                ),
                "cortex_task_id": torch.tensor(
                    [
                        int(sample.trajectory.metadata.get("cortex_task_id", -1))
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "cortex_subtask_field_weight": torch.tensor(
                    [
                        float(
                            sample.trajectory.metadata.get(
                                "cortex_subtask_field_weight", 1.0
                            )
                        )
                        for sample in progress_samples
                    ],
                    dtype=torch.float32,
                ),
                "boundary_offset": torch.tensor(
                    [
                        int(sample.boundary_offset)
                        if sample.boundary_offset is not None
                        else -100
                        for sample in progress_samples
                    ],
                    dtype=torch.long,
                ),
                "sequence_position": torch.tensor(
                    [int(sample.sequence_position) for sample in progress_samples],
                    dtype=torch.long,
                ),
            }
        )
        if getattr(
            self, "use_progress_token_subtask_contrastive_auxiliary", False
        ) and (not self.inference):
            if not causal_planner_protocol:
                raise ValueError(
                    "Progress-token adjacent-subtask contrastive supervision is supported only for causal planner batches"
                )
            batch_inputs.update(
                self._collate_adjacent_subtask_contrastive_targets(progress_samples)
            )
        if self.use_task_only_subtask_auxiliary and (not self.inference):
            if not causal_planner_protocol:
                raise ValueError(
                    "Task-only subtask auxiliary supervision is supported only for causal planner batches"
                )
            batch_inputs["task_only_subtask_inputs"] = (
                self._build_task_only_subtask_auxiliary_batch(
                    progress_samples, batch_inputs
                )
            )
        if self.completed_history_attention_mask_ratio > 0.0 and (not self.inference):
            if protocols not in (
                {"dense_causal_planner"},
                {"joint_dense_causal_planner"},
            ):
                raise ValueError(
                    "Completed-history attention masking is supported only for dense causal planner batches"
                )
            self._apply_completed_history_attention_mask(batch_inputs, progress_samples)
        observation_token_mask = self._make_observation_frame_token_mask(
            batch_inputs, progress_samples
        )
        if observation_token_mask is not None:
            labels = batch_inputs.get("labels")
            if labels is not None and torch.any(
                observation_token_mask & labels.ne(-100)
            ):
                raise ValueError("Observation visibility mask overlaps NTP targets")
            batch_inputs["observation_attention_token_mask"] = observation_token_mask
        return batch_inputs
