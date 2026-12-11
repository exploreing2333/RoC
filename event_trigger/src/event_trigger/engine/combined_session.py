from __future__ import annotations
from pathlib import Path
from event_trigger import bindings

DEFAULT_RUN_DIR = Path("system0")
DEFAULT_CHECKPOINT = Path("system0")
DEFAULT_PROGRESS_CONFIG = Path("system05")
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time
import uuid
from copy import deepcopy
from typing import Any
import numpy as np
from event_trigger.history_io import FrameStore


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def send(socket_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(str(socket_path))
        client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        with client.makefile("r", encoding="utf-8") as stream:
            return json.loads(stream.readline())


class CombinedSession:
    def __init__(
        self,
        *,
        output: Path,
        seed: int,
        episode_index: int,
        run_dir: Path,
        checkpoint: Path,
        progress_config: Path,
        system0_review_prefix: int,
        task_name: str = "episode",
    ):
        self.output = output
        self.seed = int(seed)
        self.episode_index = int(episode_index)
        self.run_dir = run_dir
        self.checkpoint = checkpoint
        self.progress_config = progress_config
        self.system0_review_prefix = int(system0_review_prefix)
        self.task_name = str(task_name)
        self.native = None
        self.model = None
        self.started = False
        self.finished = False
        self.request_id: str | None = None
        self.packet: dict[str, Any] | None = None
        self.segments: list[dict[str, Any]] = []
        self.interventions: list[dict[str, Any]] = []
        self.observation_index = 0
        self.last_committed_idx: int | None = None
        self._system0_preview_prepared_for: tuple[int, int] | None = None
        self._discarded_prepared_observation = False
        self.started_at = time.time()

    @property
    def task(self):
        return self.native.task

    def _raw_observation(self):
        reader = getattr(self.native, "raw_observation", None)
        return reader() if reader is not None else self.task.get_obs()

    def _save_rgb(self, path, pixels):
        if not hasattr(self, "_frame_store"):
            self._frame_store = FrameStore(self.output / "frames")
        self._frame_store.link(path, pixels)

    def _flush_history(self):
        """Materialize complete history before publication and at shutdown."""
        stats = {}
        cache = getattr(self.native, "_observation_cache", None)
        if cache is not None:
            stats["observations"] = dict(cache.stats)
        store = getattr(self, "_frame_store", None)
        if store is not None:
            stats["images"] = dict(store.stats)
        if hasattr(self, "_experience_manifest_writes"):
            stats["experience"] = dict(
                transitions=len(self._experience),
                chunks=len(self._chunks),
                manifest_writes=self._experience_manifest_writes,
                manifest_write_seconds=self._experience_manifest_seconds,
            )
        if stats:
            write_json(self.output / "recording_metrics.json", stats)

    def setup(self) -> dict[str, Any]:
        if self.started:
            raise RuntimeError("Episode already started")
        if self.output.exists():
            raise FileExistsError(self.output)
        self.output.mkdir(parents=True)
        (self.output / "observations").mkdir()
        self.native = bindings.create_environment(
            self.output,
            self.seed,
            self.task_name,
            controller_mode="guarded",
            record_physics_video=False,
        )
        self.native.setup()
        self.model = bindings.create_system0(
            dict(
                task_name=self.task_name,
                run_dir=str(self.run_dir),
                checkpoint_path=str(self.checkpoint),
                ckpt_setting=str(self.checkpoint),
                progress_run_config=str(self.progress_config),
                device="cuda:0",
                progress_device="cuda:1",
                action_horizon=32,
                replan_steps=32,
                num_inference_steps=10,
                inference_seed=42,
                use_action_ensembler=False,
                jpeg_parity=True,
                timing_enabled=True,
                progress_overlays=False,
                progress_stride=1,
                max_progress_new_tokens=96,
                transition_confirm_observations=1,
                numeric_progress_eval_mode="raw",
                episode_index_offset=self.episode_index,
                terminal_subtask_mode="raw",
                event_memory_mask_mode="none",
            )
        )
        bindings.reset_system0(self.model, self.episode_index)
        write_json(
            self.output / "system05_protocol.json",
            getattr(self.model.conditioner, "language_generation_receipt", None),
        )
        self.native.last_obs = self.native.observation()
        self.started = True
        write_json(
            self.output / "combined_manifest.json",
            {
                "schema": "system0_gpt_combined.v1",
                "task": self.task_name,
                "seed": self.seed,
                "baseline_episode_index": self.episode_index,
                "checkpoint": str(self.checkpoint),
                "progress_config": str(self.progress_config),
                "system0_horizon": 32,
                "system0_replan_steps": 32,
                "system0_review_prefix": self.system0_review_prefix,
                "gpt_recovery": "guarded bounded EEF",
                "semantic_supervision": "canonical stage review and transactional completed memory",
                "action_sources": ["SYSTEM0_POLICY", "GPT_ACTION"],
                "intervention_layers": ["ACTION", "SUBTASK_REVIEW_ONLY"],
                "native_success_only": True,
                "no_gt_policy_input": True,
            },
        )
        packet = self.publish("initial_review")
        if packet["step_id"] != 0:
            raise RuntimeError("Reset observation must precede the first native action")
        path = self.output / "initial_scene.json"
        images = [
            deepcopy(item) for item in packet["images"] if not item.get("source_camera")
        ]
        self.initial_scene = dict(
            episode_id=packet["episode_id"],
            step_id=0,
            instruction=packet["instruction"],
            observation_path=str(path),
            images=images,
        )
        write_json(path, self.initial_scene)
        return packet

    def _condition_summary(self) -> dict[str, Any] | None:
        condition = getattr(self.model, "_latest_progress_condition", None)
        if condition is None:
            return None
        return {
            "current_subtask": str(condition.current_subtask),
            "committed_idx": int(condition.planner_committed_idx),
            "local_progress": float(condition.local_progress),
            "global_progress": float(condition.global_progress),
            "done_probability": float(condition.done_probability),
            "language_invoked": bool(condition.language_invoked),
            "state_event": str(condition.state_event),
        }

    def _eef_summary(self) -> dict[str, Any]:
        result = {}
        for index, arm in enumerate(("left", "right")):
            result[arm] = {
                "position": self.native.last_obs["eef_positions"][index].tolist(),
                "quaternion_wxyz": self.native.last_obs["eef_quaternions_wxyz"][
                    index
                ].tolist(),
                "gripper_opening_command": float(
                    self.native.last_obs["states"][6 if arm == "left" else 13]
                ),
                "frame": "world",
                "link": "native_eef",
            }
        return result

    def _system0_policy_state_summary(self) -> dict[str, Any]:
        """Expose the state System0 actually consumes without scene truth."""
        measured = np.asarray(self.native.last_obs["states"], dtype=np.float32)
        policy_input = np.asarray(
            self.native.last_obs["command_proprio"], dtype=np.float32
        )
        if measured.shape != (14,) or policy_input.shape != (14,):
            raise RuntimeError(
                f"Expected measured and System0 policy-input states to be [14], got {measured.shape} and {policy_input.shape}"
            )
        return {
            "policy_input_state": policy_input.tolist(),
            "policy_input_semantics": "Arm drive targets plus commanded gripper openings",
            "measured_state": measured.tolist(),
            "measured_state_semantics": "physical arm qpos plus commanded gripper openings",
            "policy_input_minus_measured": (policy_input - measured).tolist(),
        }

    def _system0_proposal_summary(self, directory: Path) -> dict[str, Any] | None:
        """Persist the unexecuted System0 suffix as robot-only FK plus grippers.

        The agent uses this proposal for candidate-intent assessment.
        It uses only the URDF FK already validated by NativeSession; no object or
        future simulator state is queried.
        """
        actions = [
            np.asarray(action, dtype=np.float32).copy()
            for action in self.model.pending_actions
        ]
        if not actions:
            return None
        if any(
            (
                action.shape != (14,) or not np.isfinite(action).all()
                for action in actions
            )
        ):
            raise RuntimeError("System0 pending queue contains an invalid action")
        from scipy.spatial.transform import Rotation

        def fk_pose(transform: np.ndarray) -> dict[str, Any]:
            quaternion_xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
            return {
                "position": transform[:3, 3].tolist(),
                "quaternion_wxyz": quaternion_xyzw[[3, 0, 1, 2]].tolist(),
            }

        current_eef = self._eef_summary()
        trajectory = []
        for queue_index, action in enumerate(actions):
            item: dict[str, Any] = {"queue_index": queue_index}
            for arm, offset in (("left", 0), ("right", 7)):
                transform = (
                    self.native.root_transform
                    @ self.native.fks[arm].matrix(action[offset : offset + 6])
                    @ self.native.offsets[arm]
                )
                target = fk_pose(transform)
                position = np.asarray(target["position"], dtype=np.float64)
                current = np.asarray(current_eef[arm]["position"], dtype=np.float64)
                target.update(
                    {
                        "gripper_opening": float(action[offset + 6]),
                        "gripper_closed": bool(action[offset + 6] < 0.5),
                        "delta_position_from_current_m": (position - current).tolist(),
                    }
                )
                item[arm] = target
            trajectory.append(item)
        action_record = (
            self.model._episode_action_records[-1]
            if self.model._episode_action_records
            else None
        )
        generation_replan = (
            int(action_record["replan"])
            if action_record is not None
            else max(0, int(self.model.inference_count) - 1)
        )
        generation_step = (
            int(action_record["env_step"])
            if action_record is not None
            else int(self.model.step_count) - len(actions)
        )
        proposal_id = f"system0-r{generation_replan:04d}-s{generation_step:06d}-q{len(actions):02d}"
        proposal_path = directory / "system0_proposal.json"
        proposal = {
            "schema": "system0.robot_fk_proposal.v1",
            "proposal_id": proposal_id,
            "generated_at_model_step": generation_step,
            "replan_index": generation_replan,
            "remaining_actions": len(actions),
            "consumed_actions": max(0, int(self.model.step_count) - generation_step),
            "action_format": "absolute qpos: [left q1..q6, left opening, right q1..q6, right opening]",
            "frame": "world",
            "link": "native_eef",
            "interpretation": "robot-only kinematic targets, not predicted object motion",
            "policy_input": self._system0_policy_state_summary(),
            "injected_condition": None
            if action_record is None
            else action_record.get("condition"),
            "actions_qpos": [action.tolist() for action in actions],
            "eef_trajectory": trajectory,
        }
        write_json(proposal_path, proposal)
        return {
            "proposal_id": proposal_id,
            "proposal_path": str(proposal_path),
            "remaining_actions": len(actions),
            "generated_at_model_step": generation_step,
            "replan_index": generation_replan,
            "action_format": proposal["action_format"],
            "interpretation": proposal["interpretation"],
            "policy_input": proposal["policy_input"],
            "injected_condition": proposal["injected_condition"],
            "eef_trajectory": trajectory,
        }

    def publish(self, reason: str) -> dict[str, Any]:
        directory = self.output / "observations" / f"{self.observation_index:04d}"
        directory.mkdir(parents=True, exist_ok=False)
        images = []
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            path = directory / f"{camera}.png"
            self._save_rgb(path, self.native.last_obs[camera])
            images.append({"camera": camera, "path": str(path)})
        condition = self._condition_summary()
        system0_proposal = self._system0_proposal_summary(directory)
        self.request_id = uuid.uuid4().hex
        self.packet = {
            "schema": "system0_gpt_combined.observation.v1",
            "episode_id": f"{self.task_name}_seed{self.seed}",
            "task": self.task_name,
            "seed": self.seed,
            "step_id": int(self.task.take_action_cnt),
            "model_step": int(self.model.step_count),
            "instruction": str(self.task.get_instruction()),
            "review_reason": reason,
            "images": images,
            "current_state": self.native.last_obs["states"].tolist(),
            "current_eef": self._eef_summary(),
            "system05": condition,
            "system0": {
                "pending_actions": len(self.model.pending_actions),
                "horizon": 32,
                "replan_steps": 32,
                "review_prefix": self.system0_review_prefix,
                "policy_state": self._system0_policy_state_summary(),
            },
            "system0_proposal": system0_proposal,
            "last_segment": self.segments[-1] if self.segments else None,
            "native_success": bool(self.task.eval_success),
            "truncated": bool(
                not self.task.eval_success
                and self.task.take_action_cnt >= self.task.step_lim
            ),
            "request_id": self.request_id,
            "allowed_decisions": ["continue_system0", "gpt_eef", "stop_unrecoverable"],
            "subtask_intervention": "review-only; no rollback/commit authority in this prototype",
        }
        self._flush_history()
        write_json(directory / "observation.json", self.packet)
        write_json(self.output / "latest.json", self.packet)
        self.observation_index += 1
        return self.packet

    def _terminal(self) -> bool:
        return bool(
            self.task.eval_success or self.task.take_action_cnt >= self.task.step_lim
        )

    def _prepare_fresh_system0_proposal(self) -> None:
        """Run System0 inference from the current observation without actuation.

        The policy adapter couples proposal generation and the first
        action.  Intercept that one call, restore its model-step counter, and
        put the captured first action back on the queue.  The observation and
        System05 update remain consumed exactly once; the next real policy ACK uses
        ``_execute_system0_policy_step`` rather than ingesting the same frame again.
        """
        if self._terminal():
            return
        if self.model.pending_actions:
            raise RuntimeError("Fresh SYSTEM0 preview requires an empty action queue")
        if self._system0_preview_prepared_for is not None:
            raise RuntimeError("A SYSTEM0 preview is already prepared")
        before_native = int(self.task.take_action_cnt)
        before_model = int(self.model.step_count)
        captured: dict[str, Any] = {}
        original_take_action = self.task.take_action

        def preview_take_action(action, *arguments, **keywords):
            captured["action"] = np.asarray(action, dtype=np.float32).copy()
            captured["action_type"] = keywords.get("action_type")

        self.task.take_action = preview_take_action
        try:
            raw_observation = self._raw_observation()
            self.model.step(self.task, raw_observation)
        finally:
            self.task.take_action = original_take_action
        if int(self.task.take_action_cnt) != before_native:
            raise RuntimeError(
                "SYSTEM0 proposal preview unexpectedly advanced the simulator"
            )
        if int(self.model.step_count) != before_model + 1:
            raise RuntimeError(
                "SYSTEM0 proposal preview did not advance one temporary model step"
            )
        action = captured.get("action")
        if action is None:
            raise RuntimeError(
                "SYSTEM0 proposal preview did not capture the first action"
            )
        self.model.step_count = before_model
        self.model.pending_actions.appendleft(action)
        self._system0_preview_prepared_for = (before_native, before_model)

    def _execute_system0_policy_step(self, raw_observation: dict[str, Any]) -> None:
        """Execute either a prepared preview action or a normal policy step."""
        identity = (int(self.task.take_action_cnt), int(self.model.step_count))
        if self._system0_preview_prepared_for is None:
            self.model.step(self.task, raw_observation)
            return
        if self._system0_preview_prepared_for != identity:
            raise RuntimeError(
                f"Prepared SYSTEM0 proposal is stale: prepared={self._system0_preview_prepared_for}, current={identity}"
            )
        if not self.model.pending_actions:
            raise RuntimeError("Prepared SYSTEM0 proposal has no executable action")
        action = self.model.pending_actions.popleft()
        sim_t0 = time.perf_counter()
        self.task.take_action(action, action_type=self.model.action_control_type)
        self.model._timing["sim_s"] += time.perf_counter() - sim_t0
        self.model.step_count += 1
        self._system0_preview_prepared_for = None

    def _append_native_row(self, row: dict[str, Any]) -> None:
        with (self.output / "combined_steps.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(
                json.dumps(row, ensure_ascii=False, default=_json_default) + "\n"
            )

    def _finish(self, reason: str, *, early_stop: bool = False) -> dict[str, Any]:
        if self.finished:
            return json.loads((self.output / "result.json").read_text(encoding="utf-8"))
        self._flush_history()
        self.finished = True
        try:
            self.model.finish_episode()
        finally:
            self.native.video.close()
            self.native._close_physics_video()
        success = bool(self.task.eval_success)
        result = {
            "schema": "system0_gpt_combined.result.v1",
            "episode_id": f"{self.task_name}_seed{self.seed}",
            "task": self.task_name,
            "seed": self.seed,
            "native_success": success,
            "terminated": success,
            "truncated": bool(
                not success and self.task.take_action_cnt >= self.task.step_lim
            ),
            "early_stopped": bool(early_stop),
            "reason": reason,
            "native_actions": int(self.task.take_action_cnt),
            "model_steps": int(self.model.step_count),
            "segments": len(self.segments),
            "gpt_interventions": len(self.interventions),
            "wall_seconds": time.time() - self.started_at,
            "sensor_video": str(self.output / "sensors.mp4"),
            "physics_video": str(self.output / "physics.mp4")
            if (self.output / "physics.mp4").is_file()
            else None,
        }
        write_json(self.output / "segments.json", self.segments)
        write_json(self.output / "interventions.json", self.interventions)
        write_json(self.output / "result.json", result)
        return result

    def run_system0(self, *, steps: int, reason: str) -> dict[str, Any]:
        if not self.started or self.finished:
            raise RuntimeError("Episode is not active")
        if not 1 <= steps <= self.system0_review_prefix:
            raise ValueError(
                f"System0 prefix must be in [1,{self.system0_review_prefix}]"
            )
        start = int(self.task.take_action_cnt)
        segment = {
            "segment": len(self.segments),
            "source": "SYSTEM0_POLICY",
            "intervention_layer": None,
            "start_step": start,
            "requested_steps": int(steps),
            "reason": reason,
            "subtask_before": self._condition_summary(),
            "steps": [],
        }
        transition = None
        for _ in range(steps):
            if self._terminal():
                break
            before_physics = int(self.task.scene.physics_steps)
            before_native = int(self.task.take_action_cnt)
            old_condition = self._condition_summary()
            captured: dict[str, Any] = {}
            original_take_action = self.task.take_action

            def take_action(action, *arguments, **keywords):
                captured["action"] = np.asarray(action, dtype=np.float32).copy()
                captured["action_type"] = keywords.get("action_type")
                return original_take_action(action, *arguments, **keywords)

            self.task.take_action = take_action
            started = time.monotonic()
            try:
                raw_observation = self._raw_observation()
                self._execute_system0_policy_step(raw_observation)
            finally:
                self.task.take_action = original_take_action
            if self.task.take_action_cnt != before_native + 1:
                raise RuntimeError("System0 action did not produce one native ACK")
            self.native.last_obs = self.native.observation()
            self.native.video.append_data(self.native.mosaic(self.native.last_obs))
            new_condition = self._condition_summary()
            row = {
                "step_id": int(self.task.take_action_cnt),
                "source": "SYSTEM0_POLICY",
                "intervention_layer": None,
                "action": captured.get("action"),
                "action_type": captured.get("action_type"),
                "subtask": new_condition,
                "physics_substeps": int(self.task.scene.physics_steps) - before_physics,
                "wall_seconds": time.monotonic() - started,
                "native_success": bool(self.task.eval_success),
            }
            segment["steps"].append(row)
            self._append_native_row(row)
            old_idx = None if old_condition is None else old_condition["committed_idx"]
            new_idx = None if new_condition is None else new_condition["committed_idx"]
            if old_idx is not None and new_idx is not None and (new_idx != old_idx):
                transition = {
                    "from": old_idx,
                    "to": new_idx,
                    "at_step": int(self.task.take_action_cnt),
                }
                break
        segment.update(
            end_step=int(self.task.take_action_cnt),
            executed_steps=int(self.task.take_action_cnt) - start,
            subtask_after=self._condition_summary(),
            transition=transition,
            terminal=self._terminal(),
        )
        self.segments.append(segment)
        write_json(self.output / "segments.json", self.segments)
        if self._terminal():
            return {"result": self._finish("native_terminal"), "packet": None}
        reason_out = (
            "system05_transition_review" if transition else "system0_prefix_review"
        )
        return {"result": None, "packet": self.publish(reason_out)}

    def _discard_system0_suffix(self) -> int:
        discarded = len(self.model.pending_actions)
        identity = (int(self.task.take_action_cnt), int(self.model.step_count))
        self._discarded_prepared_observation = (
            self._system0_preview_prepared_for == identity
        )
        self.model.pending_actions.clear()
        self._system0_preview_prepared_for = None
        self.model.action_ensembler.reset()
        self.model._ensemble_committed_idx = None
        self.model._action_committed_idx = None
        return discarded

    def _ingest_before_external_action(self) -> None:
        raw_observation = self._raw_observation()
        self.model._task_env = self.task
        self.model._record_observation(raw_observation)
        instruction = str(self.task.get_instruction())
        self.model._collect_completed_progress()
        progress_due = self.model.step_count % self.model.progress_stride == 0
        if progress_due and self.model._latched_progress_condition is None:
            self.model._submit_progress(instruction, is_replan=True)
        self.model._condition_for_replan(progress_due=progress_due)

    def _sync_semantic_source_history(self) -> None:
        """Make recorded images current before a nonphysical semantic transaction."""
        for step in sorted(self.model._progress_futures):
            self.model._progress_futures[step].result()
        if self.model.progress_stride == 2:
            self.model.sync_progress_source_history()

    def run_gpt_eef(self, response: dict[str, Any]) -> dict[str, Any]:
        if not self.started or self.finished:
            raise RuntimeError("Episode is not active")
        if response.get("request_id") != self.request_id:
            raise ValueError("Stale GPT response request_id")
        if response.get("intervention_layer") != "ACTION":
            raise ValueError("This prototype accepts ACTION intervention only")
        until_target = response.get("until_target", False)
        if type(until_target) is not bool or (
            until_target and getattr(self, "owner", None) != "gpt"
        ):
            raise ValueError("until_target is an explicit exclusive Direct option")
        from event_trigger.policy_agent.robodojo.robodojo_server.gpt_only_client import (
            validate_action,
        )

        request = dict(self.packet, current_eef=self.packet["current_eef"])
        validate_action(
            {
                "request_id": response["request_id"],
                "mode": "eef",
                "steps": response["steps"],
                "reason": response["reason"],
                "target": response["target"],
            },
            request,
        )
        from .transport_path import validate_path, validate_measured_leg

        targets = validate_path(
            response,
            request,
            self._eef_summary(),
            self._grippers(),
            getattr(self, "owner", None),
        )
        transport = "transport_waypoints" in response
        from .direct_release import validate as validate_release

        release = validate_release(
            response, targets, self._grippers(), getattr(self, "owner", None)
        )
        target_index = 0
        reached_targets = []
        path_stop = None
        discarded = self._discard_system0_suffix()
        start = int(self.task.take_action_cnt)
        intervention_id = len(self.interventions)
        segment = {
            "segment": len(self.segments),
            "source": "GPT_ACTION",
            "intervention_id": intervention_id,
            "intervention_layer": "ACTION",
            "start_step": start,
            "requested_steps": int(response["steps"]),
            "reason": str(response["reason"]),
            "discarded_system0_suffix": discarded,
            "subtask_before": self._condition_summary(),
            "steps": [],
        }
        last_status = None
        waypoint = None
        for ack_index in range(int(response["steps"])):
            if self._terminal():
                break
            if not (ack_index == 0 and self._discarded_prepared_observation):
                self._ingest_before_external_action()
            target = (
                release["target"]
                if release and release["started"]
                else targets[target_index]
            )
            if transport:
                try:
                    validate_measured_leg(
                        response, request, self._eef_summary(), target
                    )
                except ValueError:
                    path_stop = "measured_leg_outside_bounds"
                    break
            proposal = self.native.controller.propose(target)
            last_status = proposal.get("controller_status")
            if not proposal.get("accepted", True):
                break
            before_physics = int(self.task.scene.physics_steps)
            before_native = int(self.task.take_action_cnt)
            started = time.monotonic()
            last_status = self.native.controller.execute(self.task, proposal["action"])
            if not last_status.get("executed", False):
                break
            if self.task.take_action_cnt != before_native + 1:
                raise RuntimeError("GPT action did not produce one native ACK")
            self.model.step_count += 1
            self._discarded_prepared_observation = False
            self.native.last_obs = self.native.observation()
            self.native.video.append_data(self.native.mosaic(self.native.last_obs))
            row = {
                "step_id": int(self.task.take_action_cnt),
                "source": "GPT_ACTION",
                "intervention_id": intervention_id,
                "intervention_layer": "ACTION",
                "action": proposal["action"],
                "target": target,
                "controller_status": last_status,
                "subtask": self._condition_summary(),
                "physics_substeps": int(self.task.scene.physics_steps) - before_physics,
                "wall_seconds": time.monotonic() - started,
                "native_success": bool(self.task.eval_success),
            }
            if transport:
                row["transport_waypoint_index"] = target_index
            segment["steps"].append(row)
            self._append_native_row(row)
            if release and release["started"]:
                release["executed_steps"] += 1
            if not last_status.get("tracking_ok", False):
                break
            if release and release["started"]:
                if release["executed_steps"] == release["requested_steps"]:
                    release["completed"] = True
                    break
                continue
            if until_target:
                from .direct_waypoint import target_feedback

                waypoint = target_feedback(self._eef_summary(), target)
                if waypoint["reached"]:
                    reached_targets.append(
                        dict(index=target_index, step_id=int(self.task.take_action_cnt))
                    )
                    if target_index == len(targets) - 1:
                        if release:
                            if (
                                int(response["steps"]) - ack_index - 1
                                < release["requested_steps"]
                            ):
                                release["stop_reason"] = (
                                    "insufficient_remaining_authorized_budget"
                                )
                                break
                            release["started"] = True
                            release["arrival_step"] = int(self.task.take_action_cnt)
                            self.native.controller.begin_eef_request(release["target"])
                            continue
                        break
                    target_index += 1
                    self.native.controller.begin_eef_request(targets[target_index])
        segment.update(
            end_step=int(self.task.take_action_cnt),
            executed_steps=int(self.task.take_action_cnt) - start,
            subtask_after=self._condition_summary(),
            controller_status=last_status,
            terminal=self._terminal(),
        )
        if until_target:
            segment["waypoint_execution"] = dict(
                until_target=True,
                feedback=waypoint,
                stop_reason=(
                    "native_terminal"
                    if self._terminal()
                    else path_stop
                    if path_stop
                    else "execution_failed"
                    if not last_status or not last_status.get("tracking_ok")
                    else "target_reached"
                    if waypoint and waypoint["reached"]
                    else "authorized_budget_used"
                ),
            )
        if transport:
            complete = len(reached_targets) == len(targets)
            reason = (
                ("path_reached" if complete else "authorized_budget_used")
                if segment["waypoint_execution"]["stop_reason"]
                in ("target_reached", "authorized_budget_used")
                else segment["waypoint_execution"]["stop_reason"]
            )
            receipt = dict(
                requested_waypoints=len(targets),
                reached_waypoints=reached_targets,
                completed=complete,
                stop_reason=reason,
                unexecuted_waypoints=deepcopy(targets[len(reached_targets) :]),
                task_success_inferred=False,
                automatic_resume=False,
            )
            segment["transport_execution"] = receipt
            if getattr(self, "_eef_request", None) is not None:
                self._eef_request["transport_execution"] = receipt
        if release:
            release.setdefault(
                "stop_reason",
                "opening_commands_completed"
                if release["completed"]
                else segment["waypoint_execution"]["stop_reason"],
            )
            segment["endpoint_release"] = deepcopy(release)
            if getattr(self, "_eef_request", None) is not None:
                self._eef_request["endpoint_release"] = deepcopy(release)
        intervention = {
            "intervention_id": intervention_id,
            "at_step": start,
            "layer": "ACTION",
            "source_before": self.segments[-1]["source"] if self.segments else None,
            "source_after": "GPT_ACTION",
            "reason": str(response["reason"]),
            "discarded_system0_suffix": discarded,
        }
        self.interventions.append(intervention)
        self.segments.append(segment)
        write_json(self.output / "segments.json", self.segments)
        write_json(self.output / "interventions.json", self.interventions)
        if self._terminal():
            return {"result": self._finish("native_terminal"), "packet": None}
        self._prepare_fresh_system0_proposal()
        return {"result": None, "packet": self.publish("gpt_action_handoff_review")}

    def stop(self, reason: str) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Visible evidence and stopping reason are required")
        self.interventions.append(
            {
                "intervention_id": len(self.interventions),
                "at_step": int(self.task.take_action_cnt),
                "layer": "ACTION",
                "decision": "stop_unrecoverable",
                "reason": reason,
            }
        )
        return self._finish(reason, early_stop=True)

    def close(self) -> None:
        # Close even a finished scene: a resident host outlives this episode.
        try:
            try:
                self._flush_history()
            finally:
                if self.model is not None:
                    bindings.release_system0(self.model)
        finally:
            self.model = None
            if self.native is not None:
                self.native.close()
                self.native = None


def brief(reply: dict[str, Any]) -> dict[str, Any]:
    packet = reply.get("packet") if isinstance(reply, dict) else None
    result = reply.get("result") if isinstance(reply, dict) else None
    return {
        "error": reply.get("error") if isinstance(reply, dict) else None,
        "packet": None
        if packet is None
        else {
            key: packet.get(key)
            for key in (
                "episode_id",
                "step_id",
                "model_step",
                "review_reason",
                "images",
                "current_eef",
                "system05",
                "system0",
                "last_segment",
                "native_success",
                "truncated",
                "request_id",
            )
        },
        "result": result,
    }
