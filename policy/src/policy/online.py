"""Stateful policy execution over the environment observation/action contract."""

from __future__ import annotations
import logging
import hashlib
import json
import os
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Optional
import cv2
import numpy as np
import torch
from policy.data import DEFAULT_PROMPT
from policy.text_context import subtask_token_ids_sha256
from policy.rgb import SEMANTIC_RGB, prepare_environment_rgb

logger = logging.getLogger(__name__)


def _qpos_action_format(processor_cfg) -> str:
    """Resolve and assert the saved 14-D qpos action contract."""
    transforms = processor_cfg.get("action_state_transforms") or []
    delta_mask = processor_cfg.get("delta_action_dim_mask")
    if not transforms:
        if delta_mask is not None:
            raise ValueError("Absolute qpos requires delta_action_dim_mask=null.")
        return "absolute_qpos_14"
    if len(transforms) != 1:
        raise ValueError(
            f"Qpos inference requires zero or one action/state transform, got {transforms}."
        )
    target = str(transforms[0].get("_target_", ""))
    if target.endswith("MaskedDeltaJointTransform"):
        return "masked_delta_qpos_14"
    if target.endswith("MaskedRelativeJointTransform"):
        return "current_relative_qpos_14"
    raise ValueError(f"Unsupported qpos action/state transform: {target!r}.")


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _jpeg_roundtrip(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.uint8)
    (ok, encoded) = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("OpenCV failed to encode an environment observation.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV failed to decode an environment observation.")
    return decoded


class OnlinePolicyBase:
    """Closed-loop environment adapter for the trained POLICY Progress policy."""

    CAMERA_MAP = {
        "cam_high": "head_camera",
        "cam_left_wrist": "left_camera",
        "cam_right_wrist": "right_camera",
    }

    def _raw_saved_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=np.uint8)
        return _jpeg_roundtrip(image) if self.jpeg_parity else image.copy()

    @staticmethod
    def _read_camera_rgb(camera) -> np.ndarray:
        rgba = camera.get_picture("Color")
        return (rgba * 255).clip(0, 255).astype(np.uint8)[..., :3]

    def capture_observation(self, task_env):
        observation = task_env.get_obs()
        if (
            not isinstance(observation, dict)
            or "observation" not in observation
            or "joint_action" not in observation
        ):
            raise TypeError(
                "Environment get_obs() must return RGB observations and joint_action"
            )
        return observation

    def _record_observation(self, observation: dict[str, Any]) -> None:
        obs = observation["observation"]
        raw_cameras = {
            key: self._raw_saved_image(obs[self.CAMERA_MAP[key]]["rgb"])
            for key in self.camera_keys
            if self.CAMERA_MAP[key] in obs
        }
        if "cam_high" not in raw_cameras:
            raise ValueError("Every policy observation must contain head_camera RGB.")
        self._latest_vae_frame = raw_cameras
        self.vae_history.append(raw_cameras)
        progress_head = prepare_environment_rgb(
            raw_cameras["cam_high"],
            getattr(self, "progress_rgb_decode_mode", SEMANTIC_RGB),
        )
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if state.shape != (14,):
            raise ValueError(
                f"Expected environment joint state [14], got {state.shape}."
            )
        self.progress_head_history.append(progress_head)
        self.progress_state_history.append(state.copy())

    def _build_progress_inputs(self):
        query_idx = len(self.progress_head_history) - 1
        return (
            tuple(self.progress_head_history),
            tuple(self.progress_state_history),
            torch.arange(query_idx + 1, dtype=torch.long),
        )

    def _get_progress_subtask_context(
        self, condition
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        """Load the exact Wan-T5 context for the online decoded subtask."""
        if self.subtask_condition_mode != "t5_text_context":
            raise RuntimeError("Decoded-subtask T5 conditioning is disabled.")
        token_ids = condition.subtask_token_ids.detach().cpu().numpy()
        token_key = subtask_token_ids_sha256(token_ids)
        cached = self._progress_subtask_context_cache.get(token_key)
        if cached is not None:
            return cached
        cached = self._encode_dynamic_progress_subtask_context(
            str(condition.current_subtask), token_key=token_key
        )
        self._progress_subtask_context_cache[token_key] = cached
        return cached

    def _encode_dynamic_progress_subtask_context(
        self, subtask: str, *, token_key: str
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        """Encode an open-vocabulary Monitor result with the training Wan-T5 path."""
        if not subtask.strip():
            raise ValueError(
                "Monitor produced an empty subtask for dynamic T5 encoding."
            )
        if self._dynamic_subtask_text_encoder is None:
            from policy.models.wan22.helpers.loader import (
                _load_registered_model,
                _resolve_configs,
            )
            from policy.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

            (_, text_config, _, tokenizer_config) = _resolve_configs(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B",
                redirect_common_files=True,
            )
            text_config.download_if_necessary()
            tokenizer_config.download_if_necessary()
            self._dynamic_subtask_text_encoder = _load_registered_model(
                text_config.path,
                "wan_video_text_encoder",
                torch_dtype=torch.bfloat16,
                device=str(self.device),
            ).eval()
            self._dynamic_subtask_wan_tokenizer = HuggingfaceTokenizer(
                name=tokenizer_config.path,
                seq_len=self.text_context_len,
                clean="whitespace",
            )
        prompt = DEFAULT_PROMPT.format(task=subtask)
        (ids, mask) = self._dynamic_subtask_wan_tokenizer(
            [prompt], return_mask=True, add_special_tokens=True
        )
        ids = ids.to(self.device)
        mask = mask.to(device=self.device, dtype=torch.bool)
        with torch.inference_mode():
            context = self._dynamic_subtask_text_encoder(ids, mask)[0]
        context = context.detach().to(device="cpu", dtype=self.dtype).contiguous()
        mask = mask[0].detach().to(device="cpu", dtype=torch.bool).contiguous()
        active = torch.nonzero(mask, as_tuple=False)
        if tuple(context.shape) != (self.text_context_len, 4096):
            raise ValueError(
                f"Dynamic decoded-subtask T5 context has shape {tuple(context.shape)}."
            )
        if int(active.numel()) == 0:
            raise ValueError("Dynamic decoded-subtask T5 mask is empty.")
        keep_length = int(active[-1].item()) + 1
        if not bool(mask[:keep_length].all()):
            raise ValueError("Dynamic decoded-subtask T5 mask is not right padded.")
        print(
            "\n[POLICY_DYNAMIC_SUBTASK_T5] "
            + json.dumps(
                {
                    "token_sha256": token_key,
                    "subtask": subtask,
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "context_len": self.text_context_len,
                    "valid_tokens": int(mask.sum().item()),
                    "encoder": "wan22_ti2v5b_training_protocol",
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
        return (context[:keep_length].contiguous(), mask[:keep_length].contiguous())

    def _run_progress(
        self,
        instruction: str,
        frames: torch.Tensor,
        states: torch.Tensor,
        history_indices: torch.Tensor,
        *,
        progress_call: int,
        replan: int,
        env_step: int,
        is_replan: bool,
    ):
        progress_t0 = time.perf_counter()
        condition = self.conditioner(
            tasks=[instruction],
            frames=[frames],
            states=[states],
            history_indices=[history_indices],
            source_task_names=[self.task_name],
        )
        self._timing["progress_s"] += time.perf_counter() - progress_t0
        self._log_progress(
            condition,
            instruction=instruction,
            progress_call=progress_call,
            replan=replan,
            env_step=env_step,
            is_replan=is_replan,
            history_indices=history_indices,
        )
        return condition

    def _progress_gate_limit(self):
        return None

    def _apply_progress_gate(self, condition, *, env_step):
        self._progress_gate_limits.pop(env_step, None)
        self._latest_progress_condition = condition
        return condition

    def _submit_progress(self, instruction: str, *, is_replan: bool) -> Future:
        if self.step_count % self.progress_stride != 0:
            raise RuntimeError(
                f"Progress inference is only allowed on the configured stride: env_step={self.step_count}, stride={self.progress_stride}."
            )
        (frames, states, history_indices) = self._build_progress_inputs()
        progress_call = self.progress_count
        self.progress_count += 1
        future = self._progress_executor.submit(
            self._run_progress,
            instruction,
            frames,
            states,
            history_indices,
            progress_call=progress_call,
            replan=self.inference_count,
            env_step=self.step_count,
            is_replan=is_replan,
        )
        self._progress_futures[self.step_count] = future
        self._progress_gate_limits[self.step_count] = self._progress_gate_limit()
        return future

    def _collect_completed_progress(self) -> bool:
        """Consume causal async results and handle a committed transition."""
        invalidated = False
        transition_step: Optional[int] = None
        transition_from: Optional[int] = None
        transition_to: Optional[int] = None
        for step in sorted(self._progress_futures):
            future = self._progress_futures[step]
            if not future.done():
                break
            condition = self._apply_progress_gate(future.result(), env_step=int(step))
            del self._progress_futures[step]
            committed_idx = int(condition.planner_committed_idx)
            if (
                self.pending_actions
                and self._action_committed_idx is not None
                and (committed_idx != self._action_committed_idx)
            ):
                invalidated = True
                transition_step = int(step)
                transition_from = int(self._action_committed_idx)
                transition_to = committed_idx
        if invalidated:
            discarded = len(self.pending_actions)
            self.pending_actions.clear()
            self.action_ensembler.reset()
            self._ensemble_committed_idx = None
            print(
                "\n[POLICY_ACTION_QUEUE_INVALIDATED] "
                + json.dumps(
                    {
                        "episode": self.episode_index,
                        "env_step": self.step_count,
                        "progress_env_step": transition_step,
                        "committed_from": transition_from,
                        "committed_to": transition_to,
                        "discarded_actions": discarded,
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )
        return invalidated

    def _wait_progress(self, env_step: int):
        if env_step not in self._progress_futures:
            raise RuntimeError(f"Missing Progress future for env_step={env_step}.")
        condition = None
        for step in sorted((key for key in self._progress_futures if key <= env_step)):
            future = self._progress_futures.pop(step)
            condition = self._apply_progress_gate(future.result(), env_step=int(step))
        if condition is None:
            raise RuntimeError(
                f"No Progress result available through env_step={env_step}."
            )
        return condition

    def _condition_for_replan(self, *, progress_due: bool):
        if progress_due:
            return self._wait_progress(self.step_count)
        if self._progress_futures:
            return self._wait_progress(max(self._progress_futures))
        if self._latest_progress_condition is None:
            raise RuntimeError(
                "Action replanning requires an earlier scheduled Progress result."
            )
        return self._latest_progress_condition

    def enable_transactional_subtask_commit(self) -> None:
        """Make Monitor successor transitions host-approved instead of automatic."""
        enable = getattr(self.conditioner, "enable_transactional_monitor", None)
        if enable is None:
            raise RuntimeError("The active Monitor conditioner lacks transactional IPC")
        enable()

    def pending_subtask_transition(self) -> dict[str, Any] | None:
        pending = getattr(self.conditioner, "pending_transition", None)
        return None if pending is None else dict(pending)

    def commit_pending_subtask_transition(self, *, proposal_id: str, instruction: str):
        """Drain ingested observations, commit one proposal, and invalidate WAM."""
        for step in sorted(self._progress_futures):
            self._progress_futures[step].result()
        self._progress_futures.clear()
        self._progress_gate_limits.clear()
        commit = getattr(self.conditioner, "commit_pending_transition", None)
        if commit is None:
            raise RuntimeError("The active Monitor conditioner lacks commit IPC")
        condition = commit(
            proposal_id=str(proposal_id),
            instruction=str(instruction),
            source_task_name=str(self.task_name),
        )
        self._latest_progress_condition = condition
        self.pending_actions.clear()
        self.action_ensembler.reset()
        self._ensemble_committed_idx = None
        self._action_committed_idx = None
        self._deferred_progress_committed_idx = None
        self._latched_progress_condition = None
        self._latched_progress_env_step = None
        self._latched_progress_from_idx = None
        print(
            "\n[POLICY_EXTERNAL_SUBTASK_COMMIT] "
            + json.dumps(
                {
                    "episode": self.episode_index,
                    "env_step": self.step_count,
                    "proposal_id": str(proposal_id),
                    "committed_idx": int(condition.planner_committed_idx),
                    "current_subtask": str(condition.current_subtask),
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
        return condition

    def _drain_progress(self) -> None:
        for step in sorted(self._progress_futures):
            self._apply_progress_gate(
                self._progress_futures[step].result(), env_step=int(step)
            )
        self._progress_futures.clear()

    def _denormalize_action(
        self, action: torch.Tensor, current_state: np.ndarray
    ) -> np.ndarray:
        if action.shape != (self.action_horizon, 14):
            raise ValueError(
                f"Expected normalized action [16,14], got {tuple(action.shape)}."
            )
        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("environment expects one merged action field.")
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        transformed_action = normalizer.backward(action.float().cpu())
        current = torch.as_tensor(current_state, dtype=torch.float32).reshape(1, -1)
        if current.shape[-1] != transformed_action.shape[-1]:
            raise ValueError(
                f"Current environment qpos does not match the Action dimension: state={tuple(current.shape)}, action={tuple(transformed_action.shape)}."
            )
        transformed = self.processor.inverse_action_state_transform(
            {"action": {action_key: transformed_action}, "state": {action_key: current}}
        )
        result = transformed["action"][action_key].numpy().astype(np.float32)
        if not np.isfinite(result).all():
            raise RuntimeError("POLICY produced a non-finite action chunk.")
        return result

    @staticmethod
    def _current_real_qpos(task_env) -> np.ndarray:
        """Read physical joints for diagnostics, never as the model anchor."""
        robot = task_env.robot
        state = np.asarray(
            robot.get_left_arm_real_jointState()
            + robot.get_right_arm_real_jointState(),
            dtype=np.float32,
        )
        if state.shape != (14,) or not np.isfinite(state).all():
            raise RuntimeError(
                f"environment returned an invalid physical qpos: {state.shape}."
            )
        return state

    @staticmethod
    def _derive_action_inference_seed(
        base_seed: int, episode_index: int, inference_count: int
    ) -> int:
        """Return a reproducible, distinct seed for each action chunk."""
        if episode_index < 0 or inference_count < 0:
            raise ValueError(
                f"Action inference seed indices must be non-negative, got episode={episode_index}, replan={inference_count}."
            )
        return int(
            (int(base_seed) + int(episode_index) * 1000003 + int(inference_count))
            % ((1 << 63) - 1)
        )

    def _log_progress(
        self,
        condition,
        *,
        instruction: str,
        progress_call: int,
        replan: int,
        env_step: int,
        is_replan: bool,
        history_indices: torch.Tensor,
    ) -> None:
        progress_log = {
            "episode": self.episode_index,
            "progress_call": progress_call,
            "replan": replan,
            "is_replan": bool(is_replan),
            "env_step": env_step,
            "progress_stride": self.progress_stride,
            "transition_confirm_observations": self.transition_confirm_observations,
            "history_indices": [int(value) for value in history_indices.tolist()],
            "instruction": instruction,
            "generated_text": condition.generated_text,
            "parse_valid": condition.parse_valid,
            "parse_error": condition.parse_error,
            "planner_repair": condition.planner_repair,
            "accepted_incomplete_plan": condition.accepted_incomplete_plan,
            "planner_update_applied": condition.planner_update_applied,
            "decoded_idx": condition.decoded_active_idx,
            "planner_idx": condition.planner_active_idx,
            "committed_idx": condition.planner_committed_idx,
            "plan_frozen": condition.planner_plan_frozen,
            "planner_committed_now": condition.planner_committed_now,
            "current_subtask": condition.current_subtask,
            "plan": list(condition.plan),
            "execution_history": list(condition.execution_history),
            "local_progress": round(condition.local_progress, 6),
            "global_progress": round(condition.global_progress, 6),
            "progress_bin": condition.progress_bin,
            "progress_confidence": round(condition.progress_confidence, 6),
            "done_probability": round(condition.done_probability, 6),
            "language_invoked": bool(condition.language_invoked),
            "state_event": condition.state_event,
            "memory_shape": list(condition.memory_tokens.shape),
            "subtask_shape": list(
                (
                    condition.subtask_layer_tokens
                    if self.progress_subtask_mode == "layerwise"
                    else condition.subtask_tokens
                ).shape
            ),
        }
        print(
            "\n[POLICY_PROGRESS] " + json.dumps(progress_log, ensure_ascii=True),
            flush=True,
        )
        self._episode_progress_records.append(progress_log)
        self._last_planner_active_idx = condition.planner_active_idx

    def step(self, task_env, observation: dict[str, Any]) -> None:
        if observation is None:
            raise ValueError(
                "environment observation is required at every action step."
            )
        self._task_env = task_env
        self._record_observation(observation)
        instruction = str(task_env.get_instruction())
        self._collect_completed_progress()
        is_replan = not self.pending_actions
        progress_due = self.step_count % self.progress_stride == 0
        if progress_due and self._latched_progress_condition is None:
            self._submit_progress(instruction, is_replan=is_replan)
        if is_replan:
            condition = self._condition_for_replan(progress_due=progress_due)
            current = (
                self._current_endpose(task_env)
                if self.endpose_action_store is not None
                else self.progress_state_history[-1]
            )
            current_real_qpos = (
                None
                if self.endpose_action_store is not None
                else self._current_real_qpos(task_env)
            )
            if (
                self.endpose_action_store is not None
                and self._episode_endpose_anchor is None
            ):
                self._episode_endpose_anchor = current.copy()
            chunk = self._infer_action_chunk(instruction, condition, current)
            delta = chunk - current[None]
            executed_chunk = chunk[: self.replan_steps]
            ensemble_contributors = 1
            executed_delta = executed_chunk - current[None]
            drive_tracking_error = (
                None if current_real_qpos is None else current - current_real_qpos
            )
            action_log = {
                "episode": self.episode_index,
                "replan": self.inference_count,
                "env_step": self.step_count,
                "condition": None
                if condition is None
                else {
                    "current_subtask": str(condition.current_subtask),
                    "committed_idx": int(condition.planner_committed_idx),
                    "local_progress": float(condition.local_progress),
                    "global_progress": float(condition.global_progress),
                    "done_probability": float(condition.done_probability),
                    "state_event": str(condition.state_event),
                },
                "horizon": self.action_horizon,
                "num_inference_steps": self.num_inference_steps,
                "inference_seed_base": self.inference_seed,
                "inference_seed": self._last_action_inference_seed,
                "inference_seed_mode": "base_plus_episode_and_replan",
                "current_state_source": "endpose"
                if current_real_qpos is None
                else "drive_target",
                "current_real_qpos": None
                if current_real_qpos is None
                else current_real_qpos.tolist(),
                "drive_minus_real_qpos": None
                if drive_tracking_error is None
                else drive_tracking_error.tolist(),
                "arm_drive_tracking_mean_abs": None
                if drive_tracking_error is None
                else float(
                    np.abs(drive_tracking_error[[*range(6), *range(7, 13)]]).mean()
                ),
                "arm_drive_tracking_max_abs": None
                if drive_tracking_error is None
                else float(
                    np.abs(drive_tracking_error[[*range(6), *range(7, 13)]]).max()
                ),
                "action_format": self.action_format,
                "executed_steps": self.replan_steps,
                "condition_mode": "decoded_t5_subtask_plus_current_state_action_cross_no_numeric_progress",
                "state_history_indices": list(
                    getattr(self, "_last_state_history_indices", ())
                )
                if self.progress_memory_mode
                in {
                    "instruction_only",
                    "compressed_progress",
                    "cross_attention_progress",
                    "subtask_state_only",
                    "current_progress_state_stream",
                }
                else None,
                "state_history_mask": list(
                    getattr(self, "_last_state_history_mask", ())
                )
                if self.progress_memory_mode
                in {
                    "instruction_only",
                    "compressed_progress",
                    "cross_attention_progress",
                    "subtask_state_only",
                    "current_progress_state_stream",
                }
                else None,
                "streaming_vae_last_encoded_step": None,
                "streaming_vae_cache_lag_steps": None,
                "streaming_vae_phase": None,
                "streaming_vae_phase_last_encoded": None,
                "temporal_ensemble": False,
                "ensemble_contributors": ensemble_contributors,
                "chunk_min": float(chunk.min()),
                "chunk_max": float(chunk.max()),
                "mean_abs_delta": float(np.abs(delta).mean()),
                "max_abs_delta": float(np.abs(delta).max()),
                "first_mean_abs_delta": float(np.abs(delta[0]).mean()),
                "first_max_abs_delta": float(np.abs(delta[0]).max()),
                "executed_first_mean_abs_delta": float(
                    np.abs(executed_delta[0]).mean()
                ),
                "executed_first_max_abs_delta": float(np.abs(executed_delta[0]).max()),
                "current": current.tolist(),
                "first": chunk[0].tolist(),
                "executed_first": executed_chunk[0].tolist(),
                "executed_last": executed_chunk[-1].tolist(),
                "executed_chunk": executed_chunk.tolist(),
                "last": chunk[-1].tolist(),
            }
            console_action_log = {
                key: value
                for (key, value) in action_log.items()
                if key != "executed_chunk"
            }
            print(
                "\n[POLICY_ACTION_CHUNK] "
                + json.dumps(console_action_log, ensure_ascii=True),
                flush=True,
            )
            self._episode_action_records.append(action_log)
            for action in executed_chunk:
                self.pending_actions.append(action)
            self._action_committed_idx = (
                None if condition is None else int(condition.planner_committed_idx)
            )
            self._deferred_progress_committed_idx = None
            self.inference_count += 1
        action = self.pending_actions.popleft()
        if (
            os.environ.get("POLICY_DEBUG_ACTIONS", "").strip().lower()
            in {"1", "true", "yes"}
            and self.step_count < 5
        ):
            current = (
                self._current_endpose(task_env)
                if self.endpose_action_store is not None
                else np.asarray(
                    task_env.robot.get_left_arm_jointState()
                    + task_env.robot.get_right_arm_jointState(),
                    dtype=np.float32,
                )
            )
            delta = np.asarray(action, dtype=np.float32) - current
            print(
                f"[POLICY_DEBUG_ACTION] step={self.step_count} current={np.array2string(current, precision=4)} action={np.array2string(action, precision=4)} delta={np.array2string(delta, precision=4)} max_abs_delta={float(np.max(np.abs(delta))):.4f}",
                flush=True,
            )
        sim_t0 = time.perf_counter()
        task_env.take_action(action, action_type=self.action_control_type)
        self._timing["sim_s"] += time.perf_counter() - sim_t0
        self.step_count += 1

    def finish_episode(self) -> None:
        self._drain_progress()
        if self.timing_enabled and self.step_count and (not self._timing_reported):
            print(
                f"\n[POLICY_TIMING] steps={self.step_count} replans={self.inference_count} progress_calls={self.progress_count} progress_s={self._timing['progress_s']:.3f} tmd_s={self._timing['tmd_s']:.3f} sim_s={self._timing['sim_s']:.3f}",
                flush=True,
            )
            self._timing_reported = True

    def finish_episode_artifacts(
        self, output_dir, *, task_name, native_success, **kwargs
    ):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for name, rows in (
            ("progress", self._episode_progress_records),
            ("actions", self._episode_action_records),
        ):
            (output / (name + ".json")).write_text(
                json.dumps(rows, ensure_ascii=False, indent=2, default=str) + "\n"
            )
        return dict(
            progress_records=len(self._episode_progress_records),
            action_records=len(self._episode_action_records),
        )

    def reset(self) -> None:
        self.finish_episode()
        self.episode_index += 1
        self.pending_actions.clear()
        self.action_ensembler.reset()
        self._ensemble_committed_idx = None
        self._action_committed_idx = None
        self.vae_history.clear()
        self._streaming_pending_vae_frames.clear()
        self._streaming_last_encoded_step = None
        self._streaming_pending_by_phase.clear()
        self._streaming_last_encoded_by_phase.clear()
        self._streaming_active_phase = None
        self._latest_vae_frame = None
        self._episode_endpose_anchor = None
        self.progress_head_history.clear()
        self.progress_state_history.clear()
        self.endpose_state_history.clear()
        if self.conditioner is not None:
            self.conditioner.reset(1)
        self.step_count = 0
        self.inference_count = 0
        self._last_action_inference_seed = None
        self.progress_count = 0
        self._last_planner_active_idx = None
        self._latest_progress_condition = None
        self._deferred_progress_committed_idx = None
        self._latched_progress_condition = None
        self._latched_progress_env_step = None
        self._latched_progress_from_idx = None
        self._progress_gate_limits.clear()
        self._task_env = None
        self._timing = {"progress_s": 0.0, "tmd_s": 0.0, "sim_s": 0.0}
        self._timing_reported = False
        self._episode_progress_records.clear()
        self._episode_action_records.clear()
