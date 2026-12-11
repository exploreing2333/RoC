"""Event-gated visual progress and transactional subtask state."""

from __future__ import annotations
import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn as nn
import yaml
from monitor.configs.experiment_configs import ModelConfig
from monitor.data.collators.subtask_rbm import SubtaskRBMBatchCollator
from monitor.data.dataset_types import ProgressSample, Trajectory
from monitor.temporal import (
    TASKSTART1_TRANSITION4_SUBTASK3_SUPERVISION_SLOTS,
    taskstart1_transition4_subtask3_layout,
)
from monitor.utils.setup_utils import setup_model_and_processor
from monitor.protocol import MonitorCondition
from monitor.utils.logger import get_logger

logger = get_logger()
_FORWARD_KEYS = {
    "input_ids",
    "attention_mask",
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "position_ids",
    "cache_position",
    "second_per_grid_ts",
    "planner_protocol_id",
    "observation_attention_token_mask",
}


@dataclass
class CompactCausalState:
    """Deployed symbolic state used by the event-gated subtask planner."""

    current_subtask: str | None = None
    current_start_frame: int = 0
    completed_subtasks: list[str] = field(default_factory=list)
    committed_idx: int = -1


@dataclass
class MonitorCortexState(CompactCausalState):
    """Exact recurrent state of the deployed Monitor Cortex planner."""

    transition_history_frames: list[int] = field(default_factory=list)
    last_frame: int = -1
    last_numeric_frame: int = -1


class FrozenMonitorConditioner(nn.Module):
    """Online Monitor path that is identical to the shared temporal-input contract."""

    numeric_stride = 1

    def __init__(
        self,
        checkpoint_path: str,
        run_config_path: str,
        max_new_tokens: int = 96,
        num_layers: int = 30,
        transition_confirm_observations: int = 1,
        capture_subtask_layers: bool = False,
        monitor_etg_decode_gate: bool = False,
        numeric_stride: int = 1,
    ):
        super().__init__()
        if type(numeric_stride) is not int or numeric_stride not in (1, 2):
            raise ValueError("Monitor numeric_stride must be 1 or 2.")
        self.numeric_stride = numeric_stride
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.run_config_path = str(Path(run_config_path).resolve())
        self.max_new_tokens = int(max_new_tokens)
        self.num_layers = int(num_layers)
        self.transition_confirm_observations = int(transition_confirm_observations)
        self.capture_subtask_layers = bool(capture_subtask_layers)
        self.monitor_etg_decode_gate = bool(monitor_etg_decode_gate)
        if self.max_new_tokens <= 0:
            raise ValueError("`max_new_tokens` must be positive.")
        if self.num_layers <= 0:
            raise ValueError("`num_layers` must be positive.")
        if self.transition_confirm_observations <= 0:
            raise ValueError("`transition_confirm_observations` must be positive.")
        with open(self.run_config_path, "r", encoding="utf-8") as handle:
            saved_config = yaml.safe_load(handle)
        saved_data = saved_config.get("data") or {}
        saved_model = saved_config.get("model") or {}
        self.event_instance_memory = bool(
            saved_data.get("event_instance_memory", False)
        )
        self.frame_sampling = str(
            saved_data.get("frame_sampling", "causal_uniform")
        ).lower()
        self.planner_protocol = str(
            saved_data.get("planner_protocol", "absolute_ordinal")
        ).lower()
        self.progress_target_space = str(
            saved_data.get("progress_target", "local")
        ).lower()
        self.keyframe_stride = int(saved_data.get("keyframe_stride", 30))
        self.planner_query_stride = int(saved_data.get("planner_query_stride", 8))
        self.dense_current_subtask_conditioning = bool(
            saved_data.get("dense_current_subtask_conditioning", False)
        )
        self.completion_skill_start_anchor = bool(
            saved_data.get("completion_skill_start_anchor", False)
        )
        monitor_contract = {
            "planner_protocol": (self.planner_protocol, "cortex_progress_planner"),
            "frame_sampling": (self.frame_sampling, "taskstart1_transition4_subtask3"),
            "max_new_tokens": (self.max_new_tokens, 96),
            "progress_target": (self.progress_target_space, "local"),
            "max_frames": (int(saved_data.get("max_frames", 0)), 8),
            "planner_query_stride": (self.planner_query_stride, 8),
            "keyframe_stride": (self.keyframe_stride, 30),
            "dense_current_subtask_conditioning": (
                self.dense_current_subtask_conditioning,
                True,
            ),
            "use_robot_state": (bool(saved_data.get("use_robot_state", False)), False),
            "use_success_head": (
                bool(saved_model.get("use_success_head", False)),
                False,
            ),
            "use_causal_etg_decision": (
                bool(saved_model.get("use_causal_etg_decision", False)),
                True,
            ),
            "causal_etg_binary_advance": (
                bool(saved_model.get("causal_etg_binary_advance", False)),
                True,
            ),
            "causal_language_schema": (
                str(saved_data.get("causal_language_schema", "")),
                "current_subtask_memory_update",
            ),
            "uniform_terminal_prompt": (
                bool(saved_data.get("uniform_terminal_prompt", False)),
                True,
            ),
            "completed_start_history": (
                bool(
                    saved_data.get("transition_history_completed_subtask_starts", False)
                ),
                True,
            ),
            "transition_confirm_observations": (
                self.transition_confirm_observations,
                1,
            ),
        }
        mismatches = {
            key: {"actual": actual, "expected": expected}
            for (key, (actual, expected)) in monitor_contract.items()
            if actual != expected
        }
        if mismatches:
            raise ValueError(f"Invalid Monitor Cortex online contract: {mismatches}")
        self.preprogress_history_stride = int(
            saved_data.get("preprogress_history_stride", 4)
        )
        model_config = ModelConfig(**saved_config["model"])
        self.use_robot_state = bool(model_config.use_robot_state)
        (tokenizer, processor, model) = setup_model_and_processor(
            model_config, hf_model_id=self.checkpoint_path
        )
        tokenizer.padding_side = "left"
        processor.tokenizer.padding_side = "left"
        model.gradient_checkpointing_disable()
        model.eval().requires_grad_(False)
        if self.num_layers > len(model.model.model.language_model.layers):
            raise ValueError("Requested cache depth exceeds Progress Model depth.")
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        collator_protocol_kwargs = {}
        collator_protocol_kwargs = {
            "causal_language_schema": str(saved_data["causal_language_schema"]),
            "uniform_terminal_prompt": bool(saved_data["uniform_terminal_prompt"]),
            "event_instance_memory": self.event_instance_memory,
        }
        self.collator = SubtaskRBMBatchCollator(
            processor=processor,
            tokenizer=tokenizer,
            max_length=4096,
            resized_height=None,
            resized_width=None,
            base_model_id=model_config.base_model_id,
            load_embeddings=False,
            use_multi_image=True,
            use_per_frame_progress_token=True,
            inference=True,
            use_visual_subtask_grounding_token=bool(
                saved_model.get("use_visual_subtask_grounding_token", False)
            ),
            dense_current_subtask_conditioning=self.dense_current_subtask_conditioning,
            completion_skill_start_anchor=self.completion_skill_start_anchor,
            causal_done_token_position=str(
                saved_data.get("causal_done_token_position", "user_query")
            ),
            **collator_protocol_kwargs,
        )
        self.hidden_dim = int(model.native_hidden_size)
        self.planner_states: list[MonitorCortexState] = []
        self.monitor_transactional_mode = False
        self._monitor_pending_transition: dict[str, Any] | None = None
        self.reset(1)
        logger.info(
            "Loaded frozen Monitor checkpoint=%s hidden_dim=%d layers=%d decode_limit=%d protocol=%s transition_confirm=%d subtask_layers=%s",
            self.checkpoint_path,
            self.hidden_dim,
            self.num_layers,
            self.max_new_tokens,
            self.planner_protocol,
            self.transition_confirm_observations,
            self.capture_subtask_layers,
        )

    def train(self, mode: bool = True):
        del mode
        super().train(False)
        self.model.eval()
        return self

    def reset(self, batch_size: int = 1) -> None:
        if int(batch_size) <= 0:
            raise ValueError("`batch_size` must be positive.")
        self.planner_states = [MonitorCortexState() for _ in range(int(batch_size))]
        self._monitor_pending_transition = None
        self._gpt_memory_version = 0
        self._gpt_memory_fingerprint = None
        self._monitor_last_input_receipt = None
        self._monitor_last_decode_receipt = None

    def enable_etg_language_gate(self) -> dict[str, Any]:
        """Select ETG-first decoding before consuming this episode's frames."""
        if not self.monitor_etg_decode_gate and any(
            (state.last_frame >= 0 for state in self.planner_states)
        ):
            raise RuntimeError(
                "Select ETG-first decoding before the first source frame"
            )
        self.monitor_etg_decode_gate = True
        return {
            "mode": "etg_first",
            "numeric_stride": self.numeric_stride,
            "scheduled_language": False,
        }

    def _monitor_source_receipt(self) -> dict[str, int]:
        state = self.planner_states[0]
        return dict(
            source_frame=state.last_frame,
            numeric_frame=state.last_numeric_frame,
            numeric_stride=self.numeric_stride,
        )

    def observe_source_frames(
        self, frames: Sequence[Any], *, query_frame: int
    ) -> dict[str, int]:
        """Observe dense RGB through query_frame without running either model head.

        Call after draining scheduled inference, before semantic transactions.
        Repeating the latest source frame is a no-op. Ingestion cannot pass an
        unconsumed numeric slot; scheduled inference remains at 0, stride, ... .
        """
        state = self.planner_states[0]
        if not isinstance(state, MonitorCortexState):
            raise RuntimeError("Source-history synchronization requires Monitor Cortex")
        next_numeric = (
            0
            if state.last_numeric_frame < 0
            else state.last_numeric_frame + self.numeric_stride
        )
        if (
            type(query_frame) is not int
            or query_frame < 0
            or len(frames) != query_frame + 1
        ):
            raise ValueError("Monitor source history must end at query_frame")
        if query_frame < state.last_frame or query_frame > next_numeric:
            raise ValueError(
                f"Monitor source sync cannot rewind or skip scheduled numeric inference: source={state.last_frame}, next_numeric={next_numeric}, query={query_frame}"
            )
        state.last_frame = query_frame
        return self._monitor_source_receipt()

    def _validate_monitor_numeric_query(self, query_frame: int) -> None:
        state = self.planner_states[0]
        if not isinstance(state, MonitorCortexState):
            raise RuntimeError("Monitor Cortex state was not initialized")
        expected = (
            0
            if state.last_numeric_frame < 0
            else state.last_numeric_frame + self.numeric_stride
        )
        if query_frame != expected or query_frame < state.last_frame:
            raise RuntimeError(
                f"Monitor numeric inference must follow the configured source-frame stride: stride={self.numeric_stride}, previous={state.last_numeric_frame}, expected={expected}, source={state.last_frame}, current={query_frame}."
            )

    def enable_monitor_transactional_mode(self) -> None:
        """Hold Monitor semantic transitions until an external arbiter commits them."""
        state = self.planner_states[0]
        if not isinstance(state, MonitorCortexState):
            raise RuntimeError("Monitor Cortex state was not initialized")
        if state.last_frame >= 0:
            raise RuntimeError(
                "Transactional Monitor mode must be enabled before the first observation"
            )
        self.monitor_transactional_mode = True
        self._monitor_pending_transition = None

    def monitor_pending_transition(self) -> dict[str, Any] | None:
        pending = self._monitor_pending_transition
        return None if pending is None else copy.deepcopy(pending)

    def commit_monitor_transition(
        self,
        *,
        proposal_id: str,
        task: str,
        source_task_name: str,
        frame_history: Sequence[Any],
    ) -> MonitorCondition:
        """Commit a pending successor without consuming another observation."""
        if not self.monitor_transactional_mode:
            raise RuntimeError("Transactional Monitor mode is not enabled")
        pending = self._monitor_pending_transition
        if pending is None:
            raise RuntimeError("No Monitor transition proposal is pending")
        if str(proposal_id) != str(pending["proposal_id"]):
            raise ValueError(
                f"Stale Monitor transition proposal: expected={pending['proposal_id']!r}, got={proposal_id!r}"
            )
        state = self.planner_states[0]
        if not isinstance(state, MonitorCortexState):
            raise RuntimeError("Monitor Cortex state was not initialized")
        if int(state.committed_idx) != int(pending["from_committed_idx"]):
            raise RuntimeError(
                "Monitor committed state changed while proposal was pending"
            )
        if self._monitor_normalize(state.current_subtask) != self._monitor_normalize(
            pending["from_subtask"]
        ):
            raise RuntimeError(
                "Monitor active subtask changed while proposal was pending"
            )
        if len(frame_history) != state.last_frame + 1:
            raise ValueError(
                f"Monitor commit must use the already-ingested contiguous frame history: history={len(frame_history)}, last_frame={state.last_frame}"
            )
        if int(pending["to_committed_idx"]) != state.committed_idx + 1:
            raise ValueError(
                "Monitor transition must advance exactly one event instance"
            )
        if pending.get("source_task_name", source_task_name) != source_task_name:
            raise ValueError(
                "Monitor transition source task changed while proposal was pending"
            )
        candidate = pending["candidate_subtask"]
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError("Monitor transition requires a nonempty successor")
        if not isinstance(pending["memory_update"], str) or self._monitor_normalize(
            pending["memory_update"]
        ) != self._monitor_normalize(state.current_subtask):
            raise ValueError(
                "Monitor transition must acknowledge the completed active subtask"
            )
        if self._monitor_normalize(candidate) == self._monitor_normalize(
            state.current_subtask
        ) and (not self._monitor_event_instance_mode(source_task_name)):
            raise ValueError(
                "Same-text Monitor transition requires a enabled event-instance memory"
            )
        state = copy.deepcopy(state)
        previous_start = int(state.current_start_frame)
        state.completed_subtasks.append(str(pending["memory_update"]).strip())
        state.current_subtask = str(pending["candidate_subtask"]).strip()
        state.current_start_frame = int(pending["proposed_at_frame"])
        state.committed_idx = int(pending["to_committed_idx"])
        if previous_start != 0:
            state.transition_history_frames.append(previous_start)
            state.transition_history_frames = state.transition_history_frames[-4:]
        query_frame = int(state.last_frame)
        sample = self._monitor_sample(
            task=task,
            source_task_name=source_task_name,
            frame_history=frame_history,
            state=state,
            query_frame=query_frame,
        )
        device = next(self.model.parameters()).device
        (progress, etg) = self._monitor_forward_heads(sample, device)
        etg_probabilities = torch.softmax(etg.float(), dim=-1)
        generated_text = str(pending.get("generated_text", ""))
        self.planner_states[0] = state
        self._monitor_pending_transition = None
        return self._compact_condition(
            state=state,
            progress_logits=progress[0],
            generated_text=generated_text,
            parse_valid=True,
            parse_error="",
            planner_update_applied=True,
            done_probability=float(etg_probabilities[0, 1].item()),
            language_invoked=False,
            state_event="external_transition_commit",
        )

    def repair_monitor_state(
        self,
        *,
        expected_subtask: str,
        expected_committed_idx: int,
        approved_current_subtask: str,
        approved_completed_subtasks: list[str],
        advance: bool,
        task: str,
        source_task_name: str,
        memory_version=None,
        frame_history: Sequence[Any],
    ) -> MonitorCondition:
        """Apply an externally evidenced semantic patch without replaying frames.

        The host owns visual completion decisions. This method checks identity
        and format only; it does not query task state or claim semantic proof.
        """
        if not self.monitor_transactional_mode:
            raise RuntimeError("Semantic repair requires transactional Monitor")
        state = self.planner_states[0]
        if not isinstance(state, MonitorCortexState) or state.last_numeric_frame < 0:
            raise RuntimeError("Monitor must have ingested an initial observation")
        if (
            state.committed_idx != expected_committed_idx
            or state.current_subtask != expected_subtask
        ):
            raise ValueError("Stale semantic repair identity")
        if len(frame_history) != state.last_frame + 1:
            raise ValueError(
                "Semantic repair must retain the contiguous observation cursor"
            )
        if (
            not isinstance(approved_current_subtask, str)
            or not approved_current_subtask.strip()
        ):
            raise ValueError("Approved active subtask must be nonempty")
        if (
            type(advance) is not bool
            or not isinstance(approved_completed_subtasks, list)
            or any(
                (
                    not isinstance(text, str) or not text.strip()
                    for text in approved_completed_subtasks
                )
            )
        ):
            raise ValueError("Explicit advance and completed-text list required")
        if len(approved_completed_subtasks) != state.committed_idx + int(advance):
            raise ValueError(
                "Approved completed memory must match the new committed stage count"
            )
        if advance:
            if self._monitor_normalize(
                approved_completed_subtasks[-1]
            ) != self._monitor_normalize(state.current_subtask):
                raise ValueError(
                    "Semantic advance must acknowledge the completed active subtask"
                )
            if self._monitor_normalize(
                approved_current_subtask
            ) == self._monitor_normalize(state.current_subtask) and (
                not self._monitor_event_instance_mode(source_task_name)
            ):
                raise ValueError(
                    "Same-text semantic advance requires a enabled event-instance memory"
                )
        if memory_version is not None and (
            type(memory_version) is not int
            or memory_version < getattr(self, "_gpt_memory_version", 0)
        ):
            raise ValueError("Stale GPT memory version")
        state = copy.deepcopy(state)
        previous_start = state.current_start_frame
        state.completed_subtasks = [
            text.strip() for text in approved_completed_subtasks
        ]
        state.current_subtask = approved_current_subtask.strip()
        if advance:
            state.committed_idx += 1
            state.current_start_frame = state.last_frame
            if previous_start != 0:
                state.transition_history_frames.append(previous_start)
                state.transition_history_frames = state.transition_history_frames[-4:]
        sample = self._monitor_sample(
            task=task,
            source_task_name=source_task_name,
            frame_history=frame_history,
            state=state,
            query_frame=state.last_frame,
            memory_version=memory_version,
        )
        device = next(self.model.parameters()).device
        (progress, etg) = self._monitor_forward_heads(sample, device)
        probabilities = torch.softmax(etg.float(), dim=-1)
        self.planner_states[0] = state
        if memory_version is not None:
            self._gpt_memory_version = memory_version
            self._gpt_memory_fingerprint = (
                state.committed_idx,
                state.current_subtask,
                tuple(state.completed_subtasks),
            )
        self._monitor_pending_transition = None
        return self._compact_condition(
            state=state,
            progress_logits=progress[0],
            generated_text="",
            parse_valid=True,
            parse_error="",
            planner_update_applied=True,
            done_probability=float(probabilities[0, 1].item()),
            language_invoked=False,
            state_event="external_semantic_repair",
        )

    def sync_gpt_memory(
        self,
        *,
        expected_subtask,
        expected_committed_idx,
        completed_subtasks,
        memory_version,
        clear_pending=False,
    ):
        """Write approved history into the real Monitor prompt state, without frames/ACK."""
        state = self.planner_states[0]
        if not self.monitor_transactional_mode or not isinstance(
            state, MonitorCortexState
        ):
            raise RuntimeError(
                "GPT memory synchronization requires transactional Monitor"
            )
        if (
            state.current_subtask != expected_subtask
            or state.committed_idx != expected_committed_idx
        ):
            raise ValueError("Stale GPT memory identity")
        if (
            not isinstance(completed_subtasks, list)
            or len(completed_subtasks) != state.committed_idx
            or any(
                (
                    not isinstance(text, str) or not text.strip()
                    for text in completed_subtasks
                )
            )
        ):
            raise ValueError("Completed memory must match committed stage count")
        previous_version = getattr(self, "_gpt_memory_version", 0)
        fingerprint = (
            state.committed_idx,
            state.current_subtask,
            tuple((text.strip() for text in completed_subtasks)),
        )
        if type(memory_version) is not int or memory_version < previous_version:
            raise ValueError("Stale GPT memory version")
        if memory_version == previous_version and getattr(
            self, "_gpt_memory_fingerprint", None
        ) not in (None, fingerprint):
            raise ValueError("Same GPT memory version cannot change approved memory")
        state.completed_subtasks = list(completed_subtasks)
        self._gpt_memory_version = memory_version
        self._gpt_memory_fingerprint = fingerprint
        if clear_pending:
            self._monitor_pending_transition = None
        return dict(
            completed_subtasks=list(state.completed_subtasks),
            current_subtask=state.current_subtask,
            committed_idx=state.committed_idx,
            memory_version=memory_version,
            last_frame=state.last_frame,
            pending_transition=self.monitor_pending_transition(),
        )

    def propose_after_gpt_completion(
        self,
        *,
        completed_subtasks,
        memory_version,
        task,
        source_task_name,
        frame_history,
    ):
        """Read-only language query on actual RGB and GPT's completed-stage list.

        Monitor was trained to receive completed *previous* stages plus the current
        stage in its active slot.  GPT's canonical list already includes the
        just-completed active stage, so translate that list back to Monitor's
        training-time representation for this read-only successor query.  GPT's
        completion remains authoritative: the ETG head cannot veto it, and the
        deployed state/index remain unchanged until external approval.
        """
        state = self.planner_states[0]
        if (
            not self.monitor_transactional_mode
            or state.last_numeric_frame < 0
            or len(frame_history) != state.last_frame + 1
        ):
            raise ValueError(
                "Successor planning requires current contiguous Monitor observations"
            )
        if (
            not isinstance(completed_subtasks, list)
            or any(
                (
                    not isinstance(text, str) or not text.strip()
                    for text in completed_subtasks
                )
            )
            or len(completed_subtasks) != state.committed_idx + 1
            or (completed_subtasks[-1] != state.current_subtask)
        ):
            raise ValueError(
                "Successor memory must include the entire completed active stage"
            )
        if type(memory_version) is not int or memory_version < getattr(
            self, "_gpt_memory_version", 0
        ):
            raise ValueError(
                "Stale or invalid GPT memory version for successor planning"
            )
        proposed = copy.deepcopy(state)
        proposed.completed_subtasks = list(completed_subtasks[:-1])
        proposed.current_subtask = str(completed_subtasks[-1])
        sample = self._monitor_sample(
            task=task,
            source_task_name=source_task_name,
            frame_history=frame_history,
            state=proposed,
            query_frame=proposed.last_frame,
            memory_version=memory_version,
        )
        device = next(self.model.parameters()).device
        (_, _, text, payload, error, _) = self._monitor_generate(sample, device)
        candidate = None if payload is None else payload.get("current_subtask")
        memory_update = None if payload is None else payload.get("memory_update")
        successor_error = error
        if successor_error is None and (
            not isinstance(candidate, str) or not candidate.strip()
        ):
            successor_error = "successor query did not return a current_subtask"
        source_event_instance_mode = self._monitor_event_instance_mode(source_task_name)
        same_text = self._monitor_normalize(candidate) == self._monitor_normalize(
            state.current_subtask
        )
        if successor_error is None and same_text and (not source_event_instance_mode):
            successor_error = "successor query repeated the completed current subtask"
        if successor_error is None and self._monitor_normalize(
            memory_update
        ) != self._monitor_normalize(state.current_subtask):
            successor_error = (
                "successor query did not acknowledge the completed current subtask"
            )
        return dict(
            proposal_id=f"gptdone-f{state.last_frame}-i{state.committed_idx}",
            from_committed_idx=state.committed_idx,
            from_subtask=state.current_subtask,
            to_committed_idx=state.committed_idx + 1,
            source_task_name=source_task_name,
            source_event_instance_mode=source_event_instance_mode,
            same_text_event_allowed=bool(
                same_text and source_event_instance_mode and (successor_error is None)
            ),
            transition_cause="gpt_full_completion",
            memory_version=memory_version,
            candidate_subtask=candidate,
            memory_update=memory_update,
            generated_text=text,
            parse_error=successor_error,
            parse_valid=successor_error is None,
            completed_input=list(completed_subtasks),
            model_completed_input=list(proposed.completed_subtasks),
            model_active_input=proposed.current_subtask,
            source_frame=state.last_frame,
            deployed_state_unchanged=True,
            input_receipt=self._monitor_last_input_receipt,
        )

    @staticmethod
    def _monitor_normalize(value: object) -> str:
        text = " ".join(str(value or "").casefold().replace("_", " ").split())
        return "task complete" if text in {"task complete", "task completed"} else text

    def _monitor_event_instance_mode(self, source_task_name: str) -> bool:
        return self.event_instance_memory

    @staticmethod
    def _monitor_parse_json(text: str) -> tuple[dict | None, str | None, bool]:
        fields = ("current_subtask", "memory_update")
        stripped = text.strip()
        decoder = json.JSONDecoder()
        candidates = [0] + [
            index for (index, character) in enumerate(stripped) if character == "{"
        ]
        payload = None
        parse_error = None
        for start in dict.fromkeys(candidates):
            try:
                (candidate, _) = decoder.raw_decode(stripped[start:])
            except json.JSONDecodeError as exc:
                parse_error = str(exc)
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break
        if payload is None:
            return (None, parse_error or "no JSON object", False)
        key_order_valid = tuple(payload.keys()) == fields
        if set(payload) != set(fields):
            return (
                payload,
                f"expected fields {fields}, got {tuple(payload)}",
                key_order_valid,
            )
        for field_name in fields:
            if field_name == "memory_update" and payload[field_name] is None:
                continue
            value = payload[field_name]
            if not isinstance(value, str) or not value.strip():
                return (
                    payload,
                    f"{field_name} is not a non-empty string",
                    key_order_valid,
                )
            payload[field_name] = value.strip()
        return (payload, None, key_order_valid)

    def _monitor_sample(
        self,
        *,
        task: str,
        source_task_name: str,
        frame_history: Sequence[Any],
        state: MonitorCortexState,
        query_frame: int,
        memory_version=None,
    ) -> ProgressSample:
        (indices, frame_valid, progress_valid) = taskstart1_transition4_subtask3_layout(
            query_frame,
            int(state.current_start_frame),
            state.transition_history_frames,
            preserve_fixed_first_with_masked_padding=True,
        )
        selected = []
        for index in indices:
            frame = frame_history[int(index)]
            if torch.is_tensor(frame):
                frame = (
                    frame.detach()
                    .to(device="cpu", dtype=torch.uint8)
                    .permute(1, 2, 0)
                    .contiguous()
                    .numpy()
                )
            selected.append(np.asarray(frame, dtype=np.uint8))
        frames_np = np.stack(selected)
        strategy = "subtask_forward"
        trajectory = Trajectory(
            frames=frames_np,
            frames_shape=tuple(frames_np.shape),
            robot_states=None,
            robot_state_schema=None,
            id=f"{source_task_name}/online/t_{query_frame}",
            task=str(task),
            data_source="episode",
            quality_label="successful",
            target_progress=[0.0]
            * len(TASKSTART1_TRANSITION4_SUBTASK3_SUPERVISION_SLOTS),
            predict_last_frame_mask=[float(value) for value in progress_valid],
            metadata={
                "temporal_strategy": "forward",
                "frame_sampling": self.frame_sampling,
                "progress_supervision_slots": list(
                    TASKSTART1_TRANSITION4_SUBTASK3_SUPERVISION_SLOTS
                ),
                "progress_target_space": self.progress_target_space,
                "frame_valid_mask": frame_valid,
                "progress_target_valid_mask": progress_valid,
                "transition_history_frames": list(state.transition_history_frames),
                "external_task_termination": False,
                "current_subtask_start_frame": int(state.current_start_frame),
            },
            data_gen_strategy=strategy,
            frame_indices=indices,
        )
        self._monitor_last_input_receipt = dict(
            query_frame=int(query_frame),
            numeric_stride=self.numeric_stride,
            current_subtask=state.current_subtask,
            completed_subtasks=list(state.completed_subtasks),
            current_subtask_start_frame=int(state.current_start_frame),
            transition_history_frames=list(state.transition_history_frames),
            frame_indices=list(indices),
            frame_valid_mask=list(frame_valid),
            memory_version=getattr(self, "_gpt_memory_version", 0)
            if memory_version is None
            else memory_version,
            memory_sha256=hashlib.sha256(
                json.dumps(state.completed_subtasks, ensure_ascii=False).encode()
            ).hexdigest(),
        )
        return ProgressSample(
            trajectory=trajectory,
            sample_type="progress",
            data_gen_strategy=strategy,
            completed_subtasks=list(state.completed_subtasks),
            active_subtask=state.current_subtask,
            plan_subtasks=[],
            prompt_plan_subtasks=[],
            execution_history=[],
            target_done=None,
            target_action=None,
            target_instruction=None,
            causal_language_schema="current_subtask_memory_update",
            target_subtask_idx=None,
            query_frame_idx=int(query_frame),
            active_subtask_idx=None,
            planner_plan_source="model_commit",
            sample_role="cortex_initial"
            if query_frame == 0
            and state.current_subtask is None
            and (not state.completed_subtasks)
            else "cortex_stable",
            planner_bootstrap=False,
            planner_protocol=self.planner_protocol,
            planner_plan_frozen=True,
            planner_forward_only=True,
        )

    def _monitor_extract_heads(self, output) -> tuple[torch.Tensor, torch.Tensor]:
        progress = output.progress_logits.float()[:, -1].detach().cpu()
        etg = output.etg_decision_logits
        if etg is None:
            raise RuntimeError("Monitor online inference requires causal ETG logits")
        etg = etg.float().detach().cpu()
        if tuple(progress.shape) != (1, 10):
            raise ValueError(
                f"Expected Monitor C51 logits [1,10], got {progress.shape}"
            )
        if tuple(etg.shape) != (1, 2):
            raise ValueError(f"Expected Monitor ETG logits [1,2], got {etg.shape}")
        return (progress, etg)

    def _monitor_forward_heads(
        self, sample: ProgressSample, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(**self._compact_inputs([sample], device))
        return self._monitor_extract_heads(output)

    def _monitor_generate(
        self, sample: ProgressSample, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, str, dict | None, str | None, bool]:
        inputs = self._compact_inputs([sample], device)
        prompt_length = int(inputs["input_ids"].shape[1])
        output = self.model.generate_with_progress(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        generated_ids = output.sequences[:, prompt_length:]
        text = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[
            0
        ].strip()
        (payload, error, key_order) = self._monitor_parse_json(text)
        (progress, etg) = self._monitor_extract_heads(output)
        return (progress, etg, text, payload, error, key_order)

    def _forward_monitor(
        self,
        *,
        task: str,
        source_task_name: str,
        frame_history: Sequence[Any],
        query_frame: int,
        force_language_query: bool = False,
    ) -> MonitorCondition:
        state = self.planner_states[0]
        self._validate_monitor_numeric_query(query_frame)
        if len(frame_history) != query_frame + 1:
            raise ValueError(
                f"Monitor online frame history must end at the current query: history={len(frame_history)}, query={query_frame}."
            )
        state.last_frame = int(query_frame)
        state.last_numeric_frame = int(query_frame)
        device = next(self.model.parameters()).device
        sample = self._monitor_sample(
            task=task,
            source_task_name=source_task_name,
            frame_history=frame_history,
            state=state,
            query_frame=query_frame,
        )
        is_query = query_frame % self.planner_query_stride == 0 or force_language_query
        language_invoked = bool(
            is_query
            and self._monitor_normalize(state.current_subtask) != "task complete"
        )
        generated_text = ""
        parse_valid = True
        parse_error = ""
        planner_update_applied = False
        state_event = (
            "terminal_frozen"
            if self._monitor_normalize(state.current_subtask) == "task complete"
            else "nonquery"
        )
        gated_heads = None
        decode_reason = "scheduled" if language_invoked else state_event
        if getattr(self, "monitor_etg_decode_gate", False):
            if state.current_subtask is None:
                language_invoked = True
                decode_reason = "initialize"
            else:
                if gated_heads is None:
                    gated_heads = self._monitor_forward_heads(sample, device)
                language_invoked = False
                if self._monitor_normalize(state.current_subtask) == "task complete":
                    state_event = "terminal_frozen"
                elif (
                    self.monitor_transactional_mode
                    and self._monitor_pending_transition is not None
                ):
                    state_event = "pending_transition_hold"
                elif int(gated_heads[1].argmax(dim=-1).item()) == 1:
                    language_invoked = True
                    state_event = "etg_advance"
                else:
                    state_event = "etg_keep"
                decode_reason = state_event
        if language_invoked and (
            self.monitor_transactional_mode
            and self._monitor_pending_transition is not None
        ):
            (progress, etg) = self._monitor_forward_heads(sample, device)
            language_invoked = False
            state_event = "pending_transition_hold"
        elif language_invoked:
            (progress, etg, generated_text, payload, raw_error, key_order_valid) = (
                self._monitor_generate(sample, device)
            )
            del key_order_valid
            if gated_heads is not None:
                (progress, etg) = gated_heads
            etg_decision = "advance" if int(etg.argmax(dim=-1).item()) == 1 else "keep"
            deployed = None if payload is None else dict(payload)
            deployed_error = raw_error
            current_before = state.current_subtask
            source_event_instance_mode = self._monitor_event_instance_mode(
                source_task_name
            )
            if current_before is not None and etg_decision == "keep":
                deployed = {"current_subtask": current_before, "memory_update": None}
                deployed_error = None
            elif current_before is not None and etg_decision == "advance":
                predicted = (
                    None if deployed is None else deployed.get("current_subtask")
                )
                if (
                    deployed is None
                    or deployed_error is not None
                    or (
                        self._monitor_normalize(predicted)
                        == self._monitor_normalize(current_before)
                        and (not source_event_instance_mode)
                    )
                ):
                    deployed_error = "causal ETG predicted advance but successor language was invalid"
            predicted = None if deployed is None else deployed.get("current_subtask")
            memory_update = None if deployed is None else deployed.get("memory_update")
            valid = deployed_error is None and bool(predicted)
            if current_before is None:
                if valid:
                    state.current_subtask = str(predicted)
                    state.current_start_frame = int(query_frame)
                    state.committed_idx = 0
                    state_event = "initialize"
                    planner_update_applied = True
                else:
                    state_event = "initial_parse_error"
            elif not valid:
                state_event = "dense_parse_error"
            elif self._monitor_normalize(predicted) == self._monitor_normalize(
                current_before
            ) and (not (source_event_instance_mode and etg_decision == "advance")):
                state_event = (
                    "dense_language_keep_with_invalid_memory"
                    if memory_update
                    else "dense_language_keep"
                )
            elif not memory_update or self._monitor_normalize(
                memory_update
            ) != self._monitor_normalize(current_before):
                state_event = "dense_language_change_invalid_memory"
            elif self.monitor_transactional_mode:
                proposal_id = f"monitor-f{int(query_frame):06d}-i{int(state.committed_idx):03d}-to{int(state.committed_idx) + 1:03d}"
                self._monitor_pending_transition = {
                    "schema": "monitor.transition_candidate.v1",
                    "proposal_id": proposal_id,
                    "proposed_at_frame": int(query_frame),
                    "from_committed_idx": int(state.committed_idx),
                    "to_committed_idx": int(state.committed_idx) + 1,
                    "source_task_name": source_task_name,
                    "source_event_instance_mode": source_event_instance_mode,
                    "same_text_event_allowed": bool(
                        source_event_instance_mode
                        and self._monitor_normalize(predicted)
                        == self._monitor_normalize(current_before)
                    ),
                    "transition_cause": "etg_advance",
                    "completed_input": list(state.completed_subtasks)
                    + [str(current_before)],
                    "memory_version": getattr(self, "_gpt_memory_version", 0),
                    "from_subtask": str(current_before),
                    "candidate_subtask": str(predicted).strip(),
                    "memory_update": str(memory_update).strip(),
                    "generated_text": generated_text,
                    "pre_update_done_probability": float(
                        torch.softmax(etg.float(), dim=-1)[0, 1].item()
                    ),
                }
                state_event = "transition_proposed"
            else:
                previous_start = int(state.current_start_frame)
                state.completed_subtasks.append(str(memory_update).strip())
                state.current_subtask = str(predicted).strip()
                state.current_start_frame = int(query_frame)
                state.committed_idx += 1
                if previous_start != 0:
                    state.transition_history_frames.append(previous_start)
                    state.transition_history_frames = state.transition_history_frames[
                        -4:
                    ]
                state_event = "dense_language_advance"
                planner_update_applied = True
            parse_valid = deployed_error is None
            parse_error = "" if deployed_error is None else str(deployed_error)
        else:
            (progress, etg) = (
                gated_heads
                if gated_heads is not None
                else self._monitor_forward_heads(sample, device)
            )
        if state.current_subtask is None:
            raise RuntimeError(
                f"Monitor initialization did not produce a deployable current subtask: error={parse_error!r}, raw={generated_text!r}."
            )
        if planner_update_applied:
            aligned_sample = self._monitor_sample(
                task=task,
                source_task_name=source_task_name,
                frame_history=frame_history,
                state=state,
                query_frame=query_frame,
            )
            (progress, _aligned_etg) = self._monitor_forward_heads(
                aligned_sample, device
            )
        etg_probabilities = torch.softmax(etg.float(), dim=-1)
        self._monitor_last_decode_receipt = {
            "source_step": int(query_frame),
            "numeric_stride": self.numeric_stride,
            "protocol": "etg_first"
            if getattr(self, "monitor_etg_decode_gate", False)
            else "cadence8",
            "decode_reason": decode_reason,
            "etg_decision": "advance"
            if int(etg.argmax(dim=-1).item()) == 1
            else "keep",
            "language_invoked": bool(language_invoked),
            "state_event": state_event,
            "committed_idx": int(state.committed_idx),
        }
        return self._compact_condition(
            state=state,
            progress_logits=progress[0],
            generated_text=generated_text,
            parse_valid=parse_valid,
            parse_error=parse_error,
            planner_update_applied=planner_update_applied,
            done_probability=float(etg_probabilities[0, 1].item()),
            language_invoked=language_invoked,
            state_event=state_event,
        )

    def _compact_condition(
        self,
        *,
        state: CompactCausalState,
        progress_logits: torch.Tensor,
        generated_text: str,
        parse_valid: bool,
        parse_error: str,
        planner_update_applied: bool,
        done_probability: float,
        language_invoked: bool,
        state_event: str,
    ) -> MonitorCondition:
        if state.current_subtask is None:
            raise RuntimeError("Monitor planner has no deployed subtask")
        token_ids = np.asarray(
            self.tokenizer.encode(state.current_subtask, add_special_tokens=False),
            dtype=np.int64,
        )
        if token_ids.size == 0:
            raise RuntimeError("Monitor planner produced an empty subtask")
        logits = progress_logits.float().reshape(-1).cpu()
        if tuple(logits.shape) != (10,):
            raise ValueError(f"Expected ten C51 logits, got {tuple(logits.shape)}")
        probabilities = torch.softmax(logits, dim=-1)
        centers = torch.linspace(0.0, 1.0, 10, dtype=probabilities.dtype)
        local_progress = float((probabilities * centers).sum().item())
        progress_bin = int(probabilities.argmax().item())
        empty_hidden = torch.empty(0, self.hidden_dim, dtype=torch.bfloat16)
        empty_layers = torch.empty(
            self.num_layers, 0, self.hidden_dim, dtype=torch.bfloat16
        )
        return MonitorCondition(
            memory_tokens=empty_layers,
            memory_mask=torch.empty(0, dtype=torch.bool),
            current_progress_tokens=empty_layers,
            current_progress_mask=torch.empty(0, dtype=torch.bool),
            subtask_tokens=empty_hidden,
            subtask_layer_tokens=None,
            subtask_mask=torch.empty(0, dtype=torch.bool),
            instruction_tokens=empty_layers,
            instruction_mask=torch.empty(0, dtype=torch.bool),
            subtask_token_ids=torch.from_numpy(token_ids),
            sequences=torch.from_numpy(token_ids.copy()),
            decoded_active_idx=int(state.committed_idx),
            planner_active_idx=int(state.committed_idx),
            planner_plan_frozen=True,
            planner_committed_idx=int(state.committed_idx),
            current_subtask=state.current_subtask,
            plan=(),
            execution_history=tuple(state.completed_subtasks),
            generated_text=generated_text,
            parse_valid=parse_valid,
            parse_error=parse_error,
            planner_repair="",
            accepted_incomplete_plan=False,
            planner_update_applied=planner_update_applied,
            planner_committed_now=planner_update_applied,
            local_progress=local_progress,
            global_progress=local_progress,
            progress_bin=progress_bin,
            progress_confidence=float(probabilities[progress_bin].item()),
            progress_logits=logits,
            done_probability=float(done_probability),
            language_invoked=bool(language_invoked),
            state_event=str(state_event),
        )

    def _compact_inputs(
        self, samples: list[ProgressSample], device: torch.device
    ) -> dict:
        batch = self.collator(samples)["progress_inputs"]
        return {
            key: value.to(device) if torch.is_tensor(value) else value
            for (key, value) in batch.items()
            if key in _FORWARD_KEYS and value is not None
        }

    @torch.inference_mode()
    def forward(self, tasks, frames, states, history_indices, source_task_names=None):
        if not len(tasks) == len(frames) == len(states) == len(history_indices) == 1:
            raise ValueError(
                "Each monitor owns one episode and requires batch size one"
            )
        source = str(source_task_names[0]) if source_task_names else "episode"
        return self._forward_monitor(
            task=str(tasks[0]),
            source_task_name=source,
            frame_history=frames[0],
            query_frame=int(history_indices[0][-1].item()),
        )
