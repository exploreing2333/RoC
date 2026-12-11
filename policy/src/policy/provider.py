from __future__ import annotations
import hashlib
import json
import re
import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional
import cv2
import numpy as np
import torch
import torchvision.transforms.functional as transforms_F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from policy.action_ensembler import ActionEnsembler
from policy.memory import OnlineInitRecentFrames
from policy.online import OnlinePolicyBase, _parse_bool, _qpos_action_format
from policy.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from monitor.client import MonitorClient
from policy.text_context import subtask_token_ids_sha256
from policy.rgb import SEMANTIC_RGB, normalize_rgb_decode_mode


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MonitoredPolicy(OnlinePolicyBase):
    """Video-action policy conditioned by Monitor's online subtask and optional progress."""

    def __init__(
        self,
        *,
        run_dir: Path,
        checkpoint_path: Path,
        progress_run_config: Path,
        task_name: str,
        device: str,
        progress_device: str,
        dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        inference_seed: int,
        max_progress_new_tokens: int,
        jpeg_parity: bool,
        timing_enabled: bool,
        use_action_ensembler: bool,
        progress_overlays: bool,
        progress_stride: int,
        transition_confirm_observations: int,
        numeric_progress_eval_mode: str = "raw",
        episode_index_offset: int = 0,
        terminal_subtask_mode: str = "raw",
        diagnostic_input_snapshots: bool = False,
        event_memory_mask_mode: str = "none",
        monitor_etg_decode_gate: bool = False,
        strict_replan_chunks: bool = False,
        progress_checkpoint_override: Path | None = None,
    ) -> None:
        if type(progress_stride) is not int or progress_stride not in (1, 2):
            raise ValueError("Monitor progress_stride must be 1 or 2 source frames.")
        self.run_dir = Path(run_dir).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.task_name = str(task_name)
        self.strict_replan_chunks = bool(strict_replan_chunks)
        self.terminal_subtask_mode = str(terminal_subtask_mode)
        self.diagnostic_input_snapshots = bool(diagnostic_input_snapshots)
        self.event_memory_mask_mode = str(event_memory_mask_mode)
        if self.event_memory_mask_mode not in {"none", "rolling", "all"}:
            raise ValueError("event_memory_mask_mode must be none, rolling, or all.")
        self._diagnostic_snapshots = []
        if self.terminal_subtask_mode not in {"raw", "hold_previous"}:
            raise ValueError("terminal_subtask_mode must be raw or hold_previous.")
        progress_run_config = Path(progress_run_config).resolve()
        required = [
            self.run_dir / "config.yaml",
            self.run_dir / "dataset_stats.json",
            self.checkpoint_path,
            progress_run_config,
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Policy evaluation inputs are missing: {missing}")
        if int(action_horizon) != 32:
            raise ValueError("This checkpoint was trained with action_horizon=32.")
        if int(replan_steps) not in {8, 24, 32}:
            raise ValueError(
                "Policy environment evaluation supports replan_steps in {8, 24, 32}."
            )
        if int(num_inference_steps) not in {10, 50}:
            raise ValueError(
                "Policy evaluation supports denoise-step ablations in {10, 50}."
            )
        if int(transition_confirm_observations) != 1:
            raise ValueError(
                "The aligned Monitor training cache used transition_confirm=1."
            )
        if int(max_progress_new_tokens) != 96:
            raise ValueError(
                "Monitor deployed Cortex decoding requires max_new_tokens=96."
            )
        if bool(use_action_ensembler):
            raise ValueError(
                "Training-compatible evaluation disables action ensembling."
            )
        cfg = OmegaConf.load(self.run_dir / "config.yaml")
        train_cfg = cfg.data.train
        self.event_memory_enabled = bool(train_cfg.get("event_memory_enabled", True))
        self.init_frame_anchor_only = bool(
            train_cfg.get("init_frame_anchor_only", False)
        )
        self.init_recent_frames = train_cfg.get("recent_frame_scope") == "subtask"
        self.event_anchors = None
        self._event_injections = []
        self._event_images = {}
        self._memory_physical_trace = []
        if (
            int(train_cfg.event_anchor_max_frames) != 2
            or int(train_cfg.recent_frame_offset) != 8
        ):
            raise ValueError("Require trajectory init and one same-subtask t-8 frame.")
        self.event_anchors = OnlineInitRecentFrames()
        processor_cfg = OmegaConf.create(
            OmegaConf.to_container(train_cfg.processor, resolve=True)
        )
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        self.init_frame_kv_enabled = model_cfg.get("init_frame_kv_config") is not None
        self.numeric_progress_conditioning = bool(
            train_cfg.get("progress_conditioning_enabled", False)
        )
        self.numeric_progress_eval_mode = (
            str(numeric_progress_eval_mode).strip().lower()
        )
        if self.numeric_progress_eval_mode not in {"raw", "dropout"}:
            raise ValueError(
                f"numeric_progress_eval_mode must be 'raw' or 'dropout', got {numeric_progress_eval_mode!r}."
            )
        if self.numeric_progress_eval_mode == "dropout":
            raise ValueError(
                "numeric progress dropout ablation requires a checkpoint trained with progress conditioning."
            )
        self.numeric_progress_eval_active = False
        camera_keys = [
            str(item["key"])
            for item in OmegaConf.to_container(
                train_cfg.shape_meta.images, resolve=True
            )
        ]
        checks = {
            "model_target": (
                str(model_cfg.get("_target_", "")),
                "policy.runtime.create_policy",
            ),
            "num_frames": (int(train_cfg.num_frames), 33),
            "history_num_frames": (int(train_cfg.history_num_frames), 1),
            "action_video_freq_ratio": (int(train_cfg.action_video_freq_ratio), 4),
            "concat_multi_camera": (str(train_cfg.concat_multi_camera), "three_camera"),
            "video_size": (list(train_cfg.video_size), [384, 320]),
            "camera_order": (
                camera_keys,
                ["cam_high", "cam_left_wrist", "cam_right_wrist"],
            ),
            "context_len": (int(train_cfg.context_len), 128),
            "load_text_encoder": (bool(model_cfg.load_text_encoder), False),
            "proprio_dim": (int(model_cfg.proprio_dim), 14),
            "action_dim": (int(model_cfg.action_dit_config.action_dim), 14),
            "action_transform": (
                processor_cfg.get("action_state_transforms", None),
                None,
            ),
            "normalization": (str(processor_cfg.norm_default_mode), "z-score"),
            "stepwise_action_norm": (
                bool(processor_cfg.use_stepwise_action_norm),
                False,
            ),
        }
        mismatches = {
            name: {"actual": actual, "expected": expected}
            for (name, (actual, expected)) in checks.items()
            if actual != expected
        }
        if mismatches:
            raise ValueError(
                "Policy training/inference contract mismatch: "
                + json.dumps(mismatches, ensure_ascii=True, default=str)
            )
        self.progress_conditioning_mode = "disabled"
        if _qpos_action_format(processor_cfg) != "absolute_qpos_14":
            raise ValueError("This checkpoint requires absolute 14-D qpos targets.")
        if progress_checkpoint_override is None:
            raise ValueError("An explicit monitor_checkpoint is required")
        progress_checkpoint = Path(progress_checkpoint_override).expanduser().resolve()
        if not progress_checkpoint.is_dir():
            raise FileNotFoundError(
                f"Monitor checkpoint directory not found: {progress_checkpoint}"
            )
        progress_cfg = OmegaConf.load(progress_run_config)
        if (
            str(progress_cfg.data.planner_protocol) != "cortex_progress_planner"
            or str(progress_cfg.data.frame_sampling)
            != "taskstart1_transition4_subtask3"
        ):
            raise ValueError(
                "Monitor run config does not implement deployed Cortex cadence."
            )
        self.progress_rgb_decode_mode = normalize_rgb_decode_mode(
            progress_cfg.data.rgb_decode_mode
        )
        if self.progress_rgb_decode_mode != SEMANTIC_RGB:
            raise ValueError(
                "Monitor must consume semantic RGB without channel reversal."
            )
        self.text_context_len = int(train_cfg.context_len)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model_cfg.skip_dit_load_from_pretrain = True
        model_cfg.mot_checkpoint_mixed_attn = False
        model_cfg.load_text_encoder = False
        model_cfg.video_dit_config.use_gradient_checkpointing = False
        model_cfg.action_dit_config.use_gradient_checkpointing = False
        self.model = instantiate(model_cfg, model_dtype=dtype, device=device)
        payload = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=True, mmap=True
        )
        step_match = re.fullmatch("step_(\\d+)\\.pt", self.checkpoint_path.name)
        checkpoint_step = int(payload.get("step", -1))
        if step_match is not None and checkpoint_step != int(step_match.group(1)):
            raise ValueError("Checkpoint payload step does not match its filename.")
        if str(payload.get("torch_dtype", "")) != "torch.bfloat16":
            raise ValueError("The policy checkpoint must declare bfloat16 parameters.")
        self.model.mot.load_state_dict(payload["mot"], strict=True)
        if self.model.proprio_encoder is None or "proprio_encoder" not in payload:
            raise ValueError("Checkpoint is missing the trained proprio encoder.")
        self.model.proprio_encoder.load_state_dict(
            payload["proprio_encoder"], strict=True
        )
        del payload
        self.model.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.processor = instantiate(processor_cfg).eval()
        self.processor.set_normalizer_from_stats(
            load_dataset_stats_from_json(str(self.run_dir / "dataset_stats.json"))
        )
        self.device = torch.device(device)
        self.progress_device = torch.device(progress_device)
        if self.device.type != "cuda" or self.progress_device.type != "cuda":
            raise ValueError("Policy and Monitor Progress both require CUDA devices.")
        policy_index = (
            torch.cuda.current_device()
            if self.device.index is None
            else int(self.device.index)
        )
        progress_index = (
            torch.cuda.current_device()
            if self.progress_device.index is None
            else int(self.progress_device.index)
        )
        if policy_index == progress_index:
            raise ValueError("Policy and Monitor Progress must use independent GPUs.")
        self.dtype = dtype
        self.conditioner = MonitorClient(
            checkpoint_path=str(progress_checkpoint),
            run_config_path=str(progress_run_config),
            max_new_tokens=int(max_progress_new_tokens),
            num_layers=int(model_cfg.video_dit_config.num_layers),
            transition_confirm_observations=int(transition_confirm_observations),
            capture_subtask_layers=False,
            device=progress_device,
            dtype=dtype,
            monitor_etg_decode_gate=monitor_etg_decode_gate,
            numeric_stride=progress_stride,
        )
        self.conditioner.to(device=progress_device, dtype=dtype).eval()
        if not self.conditioner.monitor_cortex_protocol:
            raise RuntimeError(
                "Progress conditioner did not enter the Monitor Cortex path."
            )
        self.is_native_giga = False
        self.is_tmd4 = False
        self.use_streaming_vae = False
        self.use_instruction_condition = False
        self.use_dense_state_stream = False
        self.use_current_state_action_only = False
        self.progress_memory_mode = "subtask_state_only"
        self.progress_state_tokens = 1
        self.state_history_tokens = 1
        self.state_control_offsets = (0,)
        self.endpose_state_matches_action = False
        self.endpose_model_dim = 14
        self.endpose_action_store = None
        self.action_control_type = "qpos"
        self.qpos_action_format = "absolute_qpos_14"
        self.action_format = self.qpos_action_format
        self.progress_subtask_mode = "final"
        self.subtask_condition_mode = "t5_text_context"
        self.use_progress_ordinal_context = False
        self.num_condition_latents = 1
        self.vae_temporal_factor = 4
        self.vae_history_stride = 4
        self.vae_condition_frames = 1
        self.vae_history_span = 0
        self.text_embedding_cache_dir: Optional[Path] = None
        self.text_embedding_use_true_mask = False
        self._instruction_context_cache: dict = {}
        self._progress_subtask_context_cache: dict = {}
        self._dynamic_subtask_text_encoder = None
        self._dynamic_subtask_wan_tokenizer = None
        self.action_horizon = int(action_horizon)
        self.replan_steps = int(replan_steps)
        self.num_inference_steps = int(num_inference_steps)
        self.inference_seed = int(inference_seed)
        self._last_action_inference_seed: Optional[int] = None
        self.jpeg_parity = bool(jpeg_parity)
        if not self.jpeg_parity:
            raise ValueError(
                "environment training conversion requires two-stage JPEG parity."
            )
        self.timing_enabled = bool(timing_enabled)
        self.use_action_ensembler = False
        self.progress_overlays = bool(progress_overlays)
        self.progress_stride = int(progress_stride)
        self.transition_confirm_observations = int(transition_confirm_observations)
        self.freeze_progress_after_initial = False
        self.progress_transition_gate = "none"
        self.camera_keys = camera_keys
        self.camera_shapes = {
            str(item["key"]): tuple((int(x) for x in item["shape"]))
            for item in OmegaConf.to_container(
                train_cfg.shape_meta.images, resolve=True
            )
        }
        self.pending_actions: deque[np.ndarray] = deque()
        self.action_ensembler = ActionEnsembler()
        self._ensemble_committed_idx: Optional[int] = None
        self._action_committed_idx: Optional[int] = None
        self.vae_history: deque[dict[str, np.ndarray]] = deque(maxlen=1)
        self._streaming_pending_vae_frames: deque = deque()
        self._streaming_last_encoded_step: Optional[int] = None
        self._use_phase_aligned_streaming = False
        self._streaming_phase_offsets: tuple[int, ...] = ()
        self._streaming_pending_by_phase: dict = {}
        self._streaming_last_encoded_by_phase: dict = {}
        self._streaming_active_phase: Optional[int] = None
        self._latest_vae_frame: Optional[dict[str, np.ndarray]] = None
        self._episode_endpose_anchor: Optional[np.ndarray] = None
        self.progress_head_history: list[np.ndarray] = []
        self.progress_state_history: list[np.ndarray] = []
        self.endpose_state_history: list[np.ndarray] = []
        if int(episode_index_offset) < 0:
            raise ValueError("episode_index_offset must be non-negative.")
        self.episode_index = int(episode_index_offset) - 1
        self.step_count = 0
        self.inference_count = 0
        self.progress_count = 0
        self._last_planner_active_idx: Optional[int] = None
        self._timing = {"progress_s": 0.0, "tmd_s": 0.0, "sim_s": 0.0}
        self._timing_reported = False
        self._episode_progress_records: list[dict[str, Any]] = []
        self._episode_action_records: list[dict[str, Any]] = []
        self._progress_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="policy-monitor-progress"
        )
        self._progress_futures: dict[int, Future] = {}
        self._latest_progress_condition = None
        self._deferred_progress_committed_idx: Optional[int] = None
        self._latched_progress_condition = None
        self._latched_progress_env_step: Optional[int] = None
        self._latched_progress_from_idx: Optional[int] = None
        self._progress_gate_limits: dict[int, Optional[int]] = {}
        self._task_env = None

    def _record_observation(self, observation):
        super()._record_observation(observation)
        self.event_anchors.observe(self.step_count, self._latest_vae_frame)

    def _apply_progress_gate(
        self, condition, *, env_step: int, semantic_commit: bool = False
    ):
        if (
            getattr(self, "terminal_subtask_mode", "raw") == "hold_previous"
            and str(condition.current_subtask).strip() == "task_completed"
        ):
            previous = getattr(self, "_latest_progress_condition", None)
            if (
                previous is None
                or str(previous.current_subtask).strip() == "task_completed"
            ):
                raise RuntimeError(
                    "Cannot retain a previous action subtask before one exists."
                )
            print(
                "[POLICY_TERMINAL_SUBTASK_FILTER] "
                + json.dumps(
                    {
                        "episode": self.episode_index,
                        "source_step": int(env_step),
                        "consumed_at_step": self.step_count,
                        "raw_subtask": str(condition.current_subtask),
                        "raw_committed_idx": int(condition.planner_committed_idx),
                        "effective_subtask": str(previous.current_subtask),
                        "effective_committed_idx": int(previous.planner_committed_idx),
                    }
                ),
                flush=True,
            )
            condition = previous
        selected = super()._apply_progress_gate(condition, env_step=env_step)
        if self.event_anchors is not None:
            changed = self.event_anchors.consume(
                env_step,
                selected.subtask_token_ids.detach().cpu(),
                current_step=self.step_count,
                subtask=selected.current_subtask,
                **{
                    "subtask_id": int(selected.planner_committed_idx),
                    "allow_same_frame_transition": semantic_commit,
                },
            )
            if changed:
                if int(env_step) in self.event_anchors.frames:
                    self._event_images[int(env_step)] = self.event_anchors.frames[
                        int(env_step)
                    ]
                print(
                    "[POLICY_EVENT_CAPTURE] "
                    + json.dumps(self.event_anchors.records[-1], ensure_ascii=True),
                    flush=True,
                )
        return selected

    def _collect_completed_progress(self) -> bool:
        if not getattr(self, "strict_replan_chunks", False):
            return super()._collect_completed_progress()
        for step in sorted(self._progress_futures):
            future = self._progress_futures[step]
            if not future.done():
                break
            condition = self._apply_progress_gate(future.result(), env_step=int(step))
            del self._progress_futures[step]
            committed = int(condition.planner_committed_idx)
            if (
                self.pending_actions
                and self._action_committed_idx is not None
                and (committed != self._action_committed_idx)
                and (committed != self._deferred_progress_committed_idx)
            ):
                self._deferred_progress_committed_idx = committed
                print(
                    "[POLICY_SUBTASK_DEFERRED_TO_REPLAN] "
                    + json.dumps(
                        dict(
                            episode=self.episode_index,
                            env_step=self.step_count,
                            progress_env_step=int(step),
                            committed_idx=committed,
                            remaining_actions=len(self.pending_actions),
                            next_replan_step=self.step_count
                            + len(self.pending_actions),
                        )
                    ),
                    flush=True,
                )
        return False

    def _event_mosaic(self, cameras):
        from policy.online import _jpeg_roundtrip
        from policy.utils.event_images import event_mosaic_from_decoded

        views = []
        for key in self.camera_keys:
            rgb = cv2.resize(cameras[key], (640, 480), interpolation=cv2.INTER_LINEAR)
            rgb = _jpeg_roundtrip(rgb)
            views.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1))
        return event_mosaic_from_decoded(views).unsqueeze(0)

    @torch.inference_mode()
    def _encode_event_frame(self, cameras):
        image = self._preprocess_vae_frames([cameras]).to(
            device=self.device, dtype=self.dtype
        )
        return self.model._encode_input_image_latents_tensor(
            input_image=image, tiled=False
        )

    def sync_progress_source_history(self) -> dict[str, int]:
        """Flush current RGB before a semantic transaction, without numeric inference."""
        for _, future in sorted(self._progress_futures.items()):
            future.result()
        self._collect_completed_progress()
        frames = tuple(self.progress_head_history)
        if not frames:
            raise RuntimeError(
                "Cannot sync Monitor source history before an observation."
            )
        return self.conditioner.observe_source_frames(
            frames, query_frame=len(frames) - 1
        )

    def reset(self):
        super().reset()
        self.model.clear_event_memory_cache()
        if self.event_anchors is not None:
            self.event_anchors.reset()
        self._event_injections.clear()
        self._event_images.clear()
        self._memory_physical_trace.clear()
        self._diagnostic_snapshots.clear()

    def finish_episode_artifacts(self, *args, **kwargs):
        return super().finish_episode_artifacts(*args, **kwargs)

    def _preprocess_vae_frames(
        self, selected: list[dict[str, np.ndarray]]
    ) -> torch.Tensor:
        """Reproduce the training converter and original Policy camera mosaic."""
        if len(selected) != 1:
            raise ValueError("Current-frame Policy requires exactly one observation.")
        per_camera: list[torch.Tensor] = []
        transforms = self.processor.val_transforms
        for camera_key in self.camera_keys:
            image = cv2.resize(
                selected[0][camera_key], (640, 480), interpolation=cv2.INTER_LINEAR
            )
            if self.jpeg_parity:
                from policy.online import _jpeg_roundtrip

                image = _jpeg_roundtrip(image)
            tensor = torch.from_numpy(image[None]).permute(0, 3, 1, 2)
            current_transforms = (
                transforms[camera_key]
                if isinstance(transforms, Mapping)
                else transforms
            )
            for transform in current_transforms:
                tensor = transform(tensor)
            expected = (1, *self.camera_shapes[camera_key])
            if tuple(tensor.shape) != expected:
                raise RuntimeError(
                    f"Camera {camera_key} produced {tuple(tensor.shape)}, expected {expected}."
                )
            per_camera.append(tensor)
        high = transforms_F.resize(
            per_camera[0],
            size=[256, 320],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        left = transforms_F.resize(
            per_camera[1],
            size=[128, 160],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        right = transforms_F.resize(
            per_camera[2],
            size=[128, 160],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        merged = torch.cat([high, torch.cat([left, right], dim=-1)], dim=-2)
        if tuple(merged.shape) != (1, 3, 384, 320):
            raise RuntimeError(f"Unexpected Policy mosaic: {tuple(merged.shape)}")
        return (
            merged.float()
            .mul(2.0)
            .sub(1.0)
            .to(device=self.device, dtype=self.dtype, non_blocking=True)
        )

    @torch.inference_mode()
    def _infer_action_chunk(
        self, instruction: str, condition, current_state: np.ndarray
    ) -> np.ndarray:
        if condition is None:
            raise RuntimeError(
                "Policy replanning requires an online Monitor condition."
            )
        if (
            getattr(self, "strict_replan_chunks", False)
            and self.step_count != self.inference_count * self.replan_steps
        ):
            raise RuntimeError(
                "An action chunk was interrupted before the strict replan boundary."
            )
        image = self._preprocess_vae_history()
        (subtask_context, subtask_mask) = self._get_progress_subtask_context(condition)
        if int(subtask_context.shape[0]) > self.text_context_len:
            raise ValueError("Monitor subtask exceeds the 128-token training context.")
        context = torch.zeros(self.text_context_len, 4096, dtype=self.dtype)
        context[: subtask_context.shape[0]] = subtask_context
        context[: subtask_context.shape[0]][~subtask_mask] = 0
        context_mask = torch.ones(self.text_context_len, dtype=torch.bool)
        (proprio, proprio_mask) = self._build_tmd_state_history()
        if tuple(proprio.shape) != (1, 14) or not bool(proprio_mask[0]):
            raise RuntimeError("Current normalized proprio does not match training.")
        progress_probabilities = None
        progress_present = None
        action_seed = self._derive_action_inference_seed(
            self.inference_seed, self.episode_index, self.inference_count
        )
        self._last_action_inference_seed = action_seed
        event_kwargs = {}
        if self.event_anchors is not None:
            (anchors, valid, source_steps) = self.event_anchors.model_inputs(
                self._encode_event_frame
            )
            event_kwargs = dict(
                event_anchor_latents=anchors,
                event_anchor_valid_mask=valid,
                event_memory_cache_key=(
                    self.episode_index,
                    tuple(source_steps),
                    str(condition.current_subtask),
                ),
            )
            event_kwargs["current_subtask_start"] = self.event_anchors.subtask_start
            event_kwargs["event_memory_cache_key"] = (
                self.episode_index,
                str(condition.current_subtask),
                tuple(condition.subtask_token_ids.detach().cpu().flatten().tolist()),
            )
            event_kwargs["current_frame_index"] = int(self.step_count)
            record = {
                "episode": self.episode_index,
                "env_step": self.step_count,
                "replan": self.inference_count,
                "anchor_source_steps": source_steps,
                "valid_mask": valid.cpu().tolist(),
                "latent_shape": list(anchors.shape),
                "current_subtask": str(condition.current_subtask),
                "event_memory_mask_mode": self.event_memory_mask_mode,
                "current_frame_index": event_kwargs.get("current_frame_index"),
                "current_subtask_start": event_kwargs.get("current_subtask_start"),
                "readable_anchor_source_steps": []
                if self.event_memory_mask_mode == "all"
                else source_steps[:1]
                if self.event_memory_mask_mode == "rolling"
                else source_steps,
            }
            self._event_injections.append(record)
            print("[POLICY_EVENT_INJECTION] " + json.dumps(record), flush=True)
        t0 = time.perf_counter()
        output = self.model.infer_action(
            prompt=None,
            input_image=image,
            action_horizon=self.action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            progress_probabilities=progress_probabilities,
            progress_present=progress_present,
            negative_prompt="",
            text_cfg_scale=1.0,
            num_inference_steps=self.num_inference_steps,
            event_memory_mask_mode=self.event_memory_mask_mode,
            sigma_shift=None,
            seed=action_seed,
            rand_device="cpu",
            tiled=False,
            **event_kwargs,
        )
        self._timing["tmd_s"] += time.perf_counter() - t0
        if self.diagnostic_input_snapshots and (
            self.inference_count < 8
            or not self._diagnostic_snapshots
            or self._diagnostic_snapshots[-1]["subtask"]
            != str(condition.current_subtask)
        ):
            snapshot = dict(
                env_step=self.step_count,
                replan=self.inference_count,
                current_frame_index=event_kwargs.get("current_frame_index"),
                current_subtask_start=event_kwargs.get("current_subtask_start"),
                subtask=str(condition.current_subtask),
                seed=action_seed,
                denoise_steps=self.num_inference_steps,
                event_memory_mask_mode=self.event_memory_mask_mode,
                input_image=image.detach().cpu().clone(),
                context=context.detach().cpu().clone(),
                context_mask=context_mask.detach().cpu().clone(),
                proprio=proprio.detach().cpu().clone(),
                predicted_action=output["action"].detach().cpu().clone(),
            )
            for key in ("event_anchor_latents", "event_anchor_valid_mask"):
                if key in event_kwargs:
                    snapshot[key] = event_kwargs[key].detach().cpu().clone()
            self._diagnostic_snapshots.append(snapshot)
        if self.event_anchors is not None:
            record.update(
                kv_cache_hits=self.model.event_cache_hits,
                kv_cache_misses=self.model.event_cache_misses,
            )
        token_key = subtask_token_ids_sha256(
            condition.subtask_token_ids.detach().cpu().numpy()
        )
        print(
            "[POLICY_Monitor_SUBTASK_INJECTION] "
            + json.dumps(
                {
                    "episode": self.episode_index,
                    "replan": self.inference_count,
                    "env_step": self.step_count,
                    "committed_idx": int(condition.planner_committed_idx),
                    "current_subtask": str(condition.current_subtask),
                    "policy_subtask_label": str(condition.current_subtask),
                    "subtask_token_sha256": token_key,
                    "t5_source_tokens": int(subtask_mask.sum().item()),
                    "visible_context_tokens": self.text_context_len,
                    "proprio_tokens": 1,
                    "injection": "both_experts_per_layer_cross_attention",
                    "numeric_progress": "excluded",
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
        actions = self._denormalize_action(output["action"], current_state)
        return actions


def _resolve_checkpoint(usr_args: dict[str, Any], run_dir: Path) -> Path:
    value = usr_args.get("checkpoint_path") or usr_args.get("ckpt_setting")
    path = (
        Path(str(value)).expanduser()
        if value and str(value).endswith(".pt")
        else run_dir / "policy.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {path}")
    return path


def get_model(usr_args: dict[str, Any]):
    run_dir = Path(str(usr_args["run_dir"])).expanduser()
    checkpoint_path = _resolve_checkpoint(usr_args, run_dir)
    progress_run_config = Path(str(usr_args["progress_run_config"])).expanduser()
    return MonitoredPolicy(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path,
        progress_checkpoint_override=Path(
            str(usr_args["monitor_checkpoint"])
        ).expanduser()
        if usr_args.get("monitor_checkpoint")
        else None,
        progress_run_config=progress_run_config,
        task_name=str(usr_args.get("task_name") or ""),
        device=str(usr_args.get("device") or "cuda:0"),
        progress_device=str(usr_args.get("progress_device") or "cuda:1"),
        dtype=torch.bfloat16,
        action_horizon=int(usr_args.get("action_horizon", 32)),
        replan_steps=int(usr_args.get("replan_steps", 24)),
        num_inference_steps=int(usr_args.get("num_inference_steps", 10)),
        inference_seed=int(usr_args.get("inference_seed", 42)),
        max_progress_new_tokens=int(usr_args.get("max_progress_new_tokens", 96)),
        jpeg_parity=_parse_bool(usr_args.get("jpeg_parity", True)),
        timing_enabled=_parse_bool(usr_args.get("timing_enabled", True)),
        use_action_ensembler=_parse_bool(usr_args.get("use_action_ensembler", False)),
        progress_overlays=_parse_bool(usr_args.get("progress_overlays", False)),
        progress_stride=int(usr_args.get("progress_stride", 1)),
        transition_confirm_observations=int(
            usr_args.get("transition_confirm_observations", 1)
        ),
        numeric_progress_eval_mode=str(
            usr_args.get("numeric_progress_eval_mode", "raw")
        ),
        episode_index_offset=int(usr_args.get("episode_index_offset", 0)),
        terminal_subtask_mode=str(usr_args.get("terminal_subtask_mode", "raw")),
        diagnostic_input_snapshots=_parse_bool(
            usr_args.get("diagnostic_input_snapshots", False)
        ),
        event_memory_mask_mode=str(usr_args.get("event_memory_mask_mode", "none")),
        monitor_etg_decode_gate=_parse_bool(
            usr_args.get("monitor_etg_decode_gate", False)
        ),
        strict_replan_chunks=_parse_bool(usr_args.get("strict_replan_chunks", False)),
    )


def eval(task_env, model: MonitoredPolicy, observation):
    model.step(task_env, observation)


def reset_model(model: MonitoredPolicy):
    model.reset()


def create_system0(arguments):
    required = (
        "run_dir",
        "checkpoint_path",
        "progress_run_config",
        "monitor_checkpoint",
    )
    missing = [key for key in required if not arguments.get(key)]
    if missing:
        raise ValueError("Missing policy provider settings: " + ", ".join(missing))
    return get_model(arguments)
