from __future__ import annotations
import argparse
import json
from pathlib import Path
import socket
import time
from typing import Any
import numpy as np
from event_trigger.engine.combined_session import (
    CombinedSession,
    DEFAULT_CHECKPOINT,
    DEFAULT_PROGRESS_CONFIG,
    DEFAULT_RUN_DIR,
    _json_default,
    send,
    write_json,
)

DEADLINES = {0: 344, 1: 288, 2: 272}


class EventDrivenSession(CombinedSession):
    """Host-side event monitor and single-owner combined rollout."""

    def __init__(
        self,
        *args,
        pregrasp_lead_steps: int = 8,
        pregrasp_handoff_lead_steps: int | None = None,
        pregrasp_recovery: str = "free_eef",
        pregrasp_lift_ack_steps: int = 1,
        pregrasp_gate_immediate_close: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.pregrasp_lead_steps = int(pregrasp_lead_steps)
        if pregrasp_handoff_lead_steps is None:
            pregrasp_handoff_lead_steps = self.pregrasp_lead_steps
        if not 1 <= int(pregrasp_handoff_lead_steps) <= self.pregrasp_lead_steps:
            raise ValueError(
                "pregrasp_handoff_lead_steps must be between 1 and pregrasp_lead_steps"
            )
        self.pregrasp_handoff_lead_steps = int(pregrasp_handoff_lead_steps)
        if pregrasp_recovery not in {"free_eef", "lift_handoff"}:
            raise ValueError(f"Unsupported pregrasp recovery mode: {pregrasp_recovery}")
        self.pregrasp_recovery = pregrasp_recovery
        if not 1 <= int(pregrasp_lift_ack_steps) <= 5:
            raise ValueError("pregrasp_lift_ack_steps must be between 1 and 5")
        self.pregrasp_lift_ack_steps = int(pregrasp_lift_ack_steps)
        self.pregrasp_gate_immediate_close = bool(pregrasp_gate_immediate_close)
        self._must_handoff_after_pregrasp_lift = False
        self._lift_recovery_active = False
        self.reviews: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self._resolved_request_ids: set[str] = set()
        self._next_event: dict[str, Any] | None = {
            "type": "INITIAL_REVIEW",
            "layer": "SUBTASK",
            "blocking": True,
            "evidence": {"source": "initial_observation"},
        }
        self.current_event: dict[str, Any] | None = None
        self._stage_idx: int | None = None
        self._stage_start_step = 0
        self._stage_progress: list[float] = []
        self._stage_smoothed: list[float] = []
        self._decline_streak = 0
        self._stage_fired: set[str] = set()
        self._pregrasp_cycle = 0
        self._pregrasp_approved = False
        self._closed_seen = False
        self._closure_step: int | None = None
        self._closure_z: tuple[float, float] | None = None
        self._post_lift_reviewed = False
        self._post_release_reviewed = False
        self._probation_remaining = 0
        self._recovery_active = False
        self._recovery_started_step: int | None = None
        self._recovery_subtask: str | None = None
        self._recovery_segments = 0

    def setup(self) -> dict[str, Any]:
        packet = super().setup()
        agent_dir = self.output / "agent"
        (agent_dir / "scratch").mkdir(parents=True, exist_ok=False)
        (agent_dir / "NOTES.md").write_text(
            "# Episode working memory\n\nNo confirmed task facts yet. The GPT supervisor must maintain confirmed progress, current objective, visual execution evidence, attempted recoveries, and open uncertainties here. System0 proposal intent must be assessed from the robot-only FK/gripper trajectory, not inferred from the current RGB alone.\n",
            encoding="utf-8",
        )
        combined_history = hasattr(self, "_policy_history")
        write_json(
            agent_dir / "workspace.json",
            {
                "controller_output": str(self.output),
                "history_path": str(
                    self.output
                    / (
                        "original_policy_history.json"
                        if combined_history
                        else "history.json"
                    )
                ),
                "episode_experience_path": str(self.output / "experience/manifest.json")
                if combined_history
                else None,
                "supervisor_history_path": str(self.output / "history.json")
                if combined_history
                else None,
                "observations_path": str(self.output / "observations"),
                "notes_path": str(agent_dir / "NOTES.md"),
                "scratch_path": str(agent_dir / "scratch"),
                "policy_role": "event-driven System0 supervisor and bounded recovery policy",
                "policy_inputs": [
                    "native instruction",
                    "three current RGB views",
                    "measured robot state and EEF",
                    "same-episode previous observation/result and history",
                    "System05 summary",
                    "System0 robot-only FK/gripper proposal",
                ],
                "forbidden_inputs": [
                    "object ground-truth pose",
                    "segmentation or depth",
                    "expert actions or same-seed successful rollout",
                    "hidden task predicates",
                ],
            },
        )
        manifest_path = self.output / "combined_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(
            {
                "schema": "system0_gpt_event_driven.v1",
                "supervisor_schedule": "event-driven; fixed periodic GPT review disabled",
                "system0_horizon": 32,
                "system0_replan_steps": 32,
                "normal_system0_prefix": 32,
                "pregrasp_review": {
                    "enabled": True,
                    "lead_steps": self.pregrasp_lead_steps,
                    "lead_steps_after_lift_handoff": self.pregrasp_handoff_lead_steps,
                    "trigger_source": "queued System0 gripper commands; no object GT",
                    "gpt_intent_input": "full remaining System0 robot-only FK/gripper proposal",
                    "recovery": self.pregrasp_recovery,
                    "lift_ack_steps": self.pregrasp_lift_ack_steps,
                    "gate_immediate_close": self.pregrasp_gate_immediate_close,
                },
                "progress_events": {
                    "causal_median_window": 8,
                    "peak_window": 64,
                    "decline": 0.1,
                    "decline_persistence": 8,
                    "startup_low": {
                        "min_stage_steps": 96,
                        "window": 32,
                        "threshold": 0.05,
                    },
                    "high_no_transition": {
                        "min_stage_steps": 64,
                        "window": 32,
                        "threshold": 0.95,
                    },
                    "deadlines": DEADLINES,
                },
                "semantic_supervision": "event review only; current System05 commits internally and transactional rollback/commit is not implemented",
                "gpt_context_protocol": {
                    "persistent_agent_thread": True,
                    "history_path": str(self.output / "history.json"),
                    "notes_path": str(agent_dir / "NOTES.md"),
                    "previous_observation_and_result": True,
                    "system0_robot_fk_proposal": True,
                },
                "recovery_protocol": {
                    "mode": "persistent GPT collaboration",
                    "entry": "GPT EEF takeover at POST_GRASP_FIRST_LIFT_REVIEW after visible grasp-outcome failure; PRE_GRASP checks do not enter recovery",
                    "student_prefix_during_recovery": 2,
                    "fresh_system0_proposal_after_gpt_action": True,
                    "automatic_handoff_after_gpt_action": False,
                    "exit": "explicit GPT completion of the active subtask",
                    "after_exit": "restore normal event-driven SYSTEM0 triggers",
                },
            }
        )
        write_json(manifest_path, manifest)
        return packet

    @staticmethod
    def _history_observation(packet: dict[str, Any]) -> dict[str, Any]:
        proposal = packet.get("system0_proposal")
        proposal_reference = None
        if proposal is not None:
            proposal_reference = {
                key: proposal.get(key)
                for key in (
                    "proposal_id",
                    "proposal_path",
                    "remaining_actions",
                    "generated_at_model_step",
                    "replan_index",
                    "injected_condition",
                )
            }
        return {
            "episode_id": packet.get("episode_id"),
            "step_id": packet.get("step_id"),
            "model_step": packet.get("model_step"),
            "images": packet.get("images"),
            "current_state": packet.get("current_state"),
            "current_eef": packet.get("current_eef"),
            "system05": packet.get("system05"),
            "system0": packet.get("system0"),
            "system0_proposal": proposal_reference,
            "supervisor_event": packet.get("supervisor_event"),
            "native_success": packet.get("native_success"),
            "truncated": packet.get("truncated"),
        }

    @staticmethod
    def _history_segment(segment: dict[str, Any]) -> dict[str, Any]:
        return {
            "segment": segment.get("segment"),
            "source": segment.get("source"),
            "intervention_layer": segment.get("intervention_layer"),
            "start_step": segment.get("start_step"),
            "end_step": segment.get("end_step"),
            "executed_steps": segment.get("executed_steps"),
            "reason": segment.get("reason"),
            "discarded_system0_suffix": segment.get("discarded_system0_suffix"),
            "subtask_before": segment.get("subtask_before"),
            "subtask_after": segment.get("subtask_after"),
            "supervisor_event": segment.get("supervisor_event"),
            "controller_status": segment.get("controller_status"),
            "terminal": segment.get("terminal"),
            "steps": segment.get("steps", []),
        }

    def _finalize_pending_history(self) -> None:
        if not self.history or self.history[-1].get("result") is not None:
            return
        record = self.history[-1]
        segment_count_before = int(record["segment_count_before"])
        if len(self.segments) <= segment_count_before:
            return
        record["result"] = self._history_segment(self.segments[-1])
        record["result"]["native_success_after"] = bool(self.task.eval_success)
        record["result"]["step_after"] = int(self.task.take_action_cnt)
        write_json(self.output / "history.json", self.history)

    def publish(self, reason: str) -> dict[str, Any]:
        self._finalize_pending_history()
        packet = super().publish(reason)
        event = self._next_event
        if event is None:
            event = {
                "type": "UNSPECIFIED_REVIEW",
                "layer": "ACTION",
                "blocking": True,
                "evidence": {"reason": reason},
            }
        event = dict(event)
        event["at_step"] = int(self.task.take_action_cnt)
        packet["supervisor_event"] = event
        packet["review_policy"] = "event-driven; no fixed chunk review"
        packet["allowed_decisions"] = [
            "continue_system0_until_event",
            "gpt_eef",
            "stop_unrecoverable",
        ]
        packet["history_path"] = str(self.output / "history.json")
        packet["notes_path"] = str(self.output / "agent" / "NOTES.md")
        packet["previous_observation"] = (
            self.history[-1]["observation"] if self.history else None
        )
        packet["previous_result"] = (
            self.history[-1].get("result") if self.history else None
        )
        packet["history_records"] = len(self.history)
        packet["control_phase"] = (
            "GPT_RECOVERY_ACTIVE" if self._recovery_active else "EVENT_DRIVEN_SYSTEM0"
        )
        packet["recovery"] = {
            "active": self._recovery_active,
            "started_step": self._recovery_started_step,
            "subtask": self._recovery_subtask,
            "segments": self._recovery_segments,
            "handoff_rule": "Continue collaborative recovery until the current subtask has visible completion evidence and GPT explicitly completes handoff.",
        }
        if self._recovery_active:
            packet["allowed_decisions"] = [
                "continue_system0_recovery_prefix",
                "gpt_eef",
                "complete_recovery_and_handoff",
                "stop_unrecoverable",
            ]
        self.current_event = event
        self._next_event = None
        self.packet = packet
        write_json(self.output / "latest.json", packet)
        write_json(
            self.output
            / "observations"
            / f"{self.observation_index - 1:04d}"
            / "observation.json",
            packet,
        )
        write_json(self.output / "history.json", self.history)
        return packet

    def _record_review(self, *, request_id: str, decision: str, reason: str) -> None:
        if request_id != self.request_id:
            raise ValueError("Stale GPT review request_id")
        if request_id in self._resolved_request_ids:
            raise ValueError("GPT review request_id was already resolved")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("GPT review reason is required")
        event = dict(self.current_event or {})
        row = {
            "review_id": len(self.reviews),
            "request_id": request_id,
            "at_step": int(self.task.take_action_cnt),
            "event_type": str(event.get("type", "UNKNOWN")),
            "layer": str(event.get("layer", "UNKNOWN")),
            "decision": decision,
            "reason": reason,
            "event": event,
        }
        self.reviews.append(row)
        self.history.append(
            {
                "decision": len(self.history),
                "request_id": request_id,
                "observation": self._history_observation(self.packet),
                "response": {
                    "decision": decision,
                    "reason": reason,
                    "event_type": str(event.get("type", "UNKNOWN")),
                    "intervention_layer": str(event.get("layer", "UNKNOWN")),
                },
                "segment_count_before": len(self.segments),
                "result": None,
            }
        )
        self._resolved_request_ids.add(request_id)
        write_json(self.output / "reviews.json", self.reviews)
        write_json(self.output / "history.json", self.history)

    def _condition_event_update(
        self, old_condition: dict[str, Any] | None, new_condition: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if new_condition is None:
            return None
        new_idx = int(new_condition["committed_idx"])
        if self._stage_idx is None:
            self._stage_idx = new_idx
            self._stage_start_step = int(self.task.take_action_cnt)
            self._stage_progress.clear()
            self._stage_smoothed.clear()
            self._stage_fired.clear()
            self._decline_streak = 0
        old_idx = None if old_condition is None else int(old_condition["committed_idx"])
        if old_idx is not None and new_idx != old_idx:
            self._stage_idx = new_idx
            self._stage_start_step = int(self.task.take_action_cnt)
            self._stage_progress.clear()
            self._stage_smoothed.clear()
            self._stage_fired.clear()
            self._decline_streak = 0
            return {
                "type": "System05_TRANSITION_REVIEW",
                "layer": "SUBTASK",
                "blocking": True,
                "evidence": {
                    "from_committed_idx": old_idx,
                    "to_committed_idx": new_idx,
                    "candidate_subtask": new_condition["current_subtask"],
                    "transactional_limit": "System05 transition already committed internally",
                },
            }
        progress = float(new_condition["local_progress"])
        self._stage_progress.append(progress)
        if len(self._stage_progress) >= 8:
            smooth = float(np.median(self._stage_progress[-8:]))
            self._stage_smoothed.append(smooth)
            peak = max(self._stage_smoothed[-64:])
            decline = peak - smooth
            self._decline_streak = self._decline_streak + 1 if decline >= 0.1 else 0
            if (
                self._decline_streak >= 8
                and "PROGRESS_DECLINE" not in self._stage_fired
            ):
                self._stage_fired.add("PROGRESS_DECLINE")
                return {
                    "type": "PROGRESS_DECLINE_REVIEW",
                    "layer": "SUBTASK",
                    "blocking": True,
                    "evidence": {
                        "smooth_progress": smooth,
                        "recent_peak": peak,
                        "decline": decline,
                        "persistence": self._decline_streak,
                    },
                }
            stage_age = int(self.task.take_action_cnt) - self._stage_start_step
            if (
                stage_age >= 96
                and len(self._stage_smoothed) >= 32
                and (max(self._stage_smoothed[-32:]) <= 0.05)
                and ("STARTUP_LOW" not in self._stage_fired)
            ):
                self._stage_fired.add("STARTUP_LOW")
                return {
                    "type": "STARTUP_LOW_PROGRESS_REVIEW",
                    "layer": "SUBTASK",
                    "blocking": True,
                    "evidence": {
                        "stage_age": stage_age,
                        "max_smooth_last32": max(self._stage_smoothed[-32:]),
                    },
                }
            if (
                stage_age >= 64
                and len(self._stage_smoothed) >= 32
                and (min(self._stage_smoothed[-32:]) >= 0.95)
                and ("HIGH_NO_TRANSITION" not in self._stage_fired)
            ):
                self._stage_fired.add("HIGH_NO_TRANSITION")
                return {
                    "type": "HIGH_PROGRESS_NO_TRANSITION_REVIEW",
                    "layer": "SUBTASK",
                    "blocking": True,
                    "evidence": {
                        "stage_age": stage_age,
                        "min_smooth_last32": min(self._stage_smoothed[-32:]),
                    },
                }
            deadline = DEADLINES.get(new_idx)
            if (
                deadline is not None
                and stage_age >= deadline
                and ("STAGE_DEADLINE" not in self._stage_fired)
            ):
                self._stage_fired.add("STAGE_DEADLINE")
                return {
                    "type": "STAGE_DEADLINE_REVIEW",
                    "layer": "SUBTASK",
                    "blocking": True,
                    "evidence": {"stage_age": stage_age, "deadline": deadline},
                }
        return None

    def _grippers(self) -> tuple[float, float]:
        state = self.native.last_obs["states"]
        return (float(state[6]), float(state[13]))

    def _eef_z(self) -> tuple[float, float]:
        positions = self.native.last_obs["eef_positions"]
        return (float(positions[0][2]), float(positions[1][2]))

    def _operation_event(self) -> dict[str, Any] | None:
        (left, right) = self._grippers()
        current_min = min(left, right)
        if self._pregrasp_approved:
            if current_min < 0.75:
                self._closed_seen = True
                if self._closure_step is None:
                    self._closure_step = int(self.task.take_action_cnt)
                    self._closure_z = self._eef_z()
            if self._closed_seen and min(left, right) > 0.95:
                self._pregrasp_cycle += 1
                self._pregrasp_approved = False
                self._lift_recovery_active = False
                if not self._post_release_reviewed:
                    self._post_release_reviewed = True
                    return {
                        "type": "POST_RELEASE_REVIEW",
                        "layer": "ACTION",
                        "blocking": True,
                        "evidence": {
                            "grippers": [left, right],
                            "grasp_cycle": self._pregrasp_cycle,
                        },
                    }
        if (
            self._closed_seen
            and (not self._post_lift_reviewed)
            and (self._closure_z is not None)
        ):
            current_z = self._eef_z()
            lift = max(
                current_z[0] - self._closure_z[0], current_z[1] - self._closure_z[1]
            )
            if lift >= 0.01:
                self._post_lift_reviewed = True
                return {
                    "type": "POST_GRASP_FIRST_LIFT_REVIEW",
                    "layer": "ACTION",
                    "blocking": True,
                    "evidence": {
                        "closure_step": self._closure_step,
                        "lift_m": lift,
                        "grippers": [left, right],
                    },
                }
        if not self._pregrasp_approved and min(left, right) >= 0.95:
            effective_lead_steps = (
                self.pregrasp_handoff_lead_steps
                if self._lift_recovery_active
                else self.pregrasp_lead_steps
            )
            queued = list(self.model.pending_actions)[:effective_lead_steps]
            if queued:
                gripper_plan = [
                    [float(action[6]), float(action[13])] for action in queued
                ]
                first_close = next(
                    (
                        offset
                        for (offset, values) in enumerate(gripper_plan, start=1)
                        if min(values) < 0.95
                    ),
                    None,
                )
                if first_close is not None:
                    return {
                        "type": "PRE_GRASP_REVIEW",
                        "layer": "ACTION",
                        "blocking": True,
                        "evidence": {
                            "grasp_cycle": self._pregrasp_cycle,
                            "lift_recovery_active": self._lift_recovery_active,
                            "effective_lead_steps": effective_lead_steps,
                            "current_grippers": [left, right],
                            "first_close_in_actions": first_close,
                            "queued_grippers": gripper_plan,
                            "pending_actions": len(self.model.pending_actions),
                        },
                    }
        return None

    def _execute_system0_step(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        before_physics = int(self.task.scene.physics_steps)
        before_native = int(self.task.take_action_cnt)
        old_condition = self._condition_summary()
        captured: dict[str, Any] = {}
        original_take_action = self.task.take_action
        grippers_before = self._grippers()

        def take_action(action, *arguments, **keywords):
            planned_action = np.asarray(action, dtype=np.float32).copy()
            executed_action = planned_action.copy()
            suppress_close = (
                self.pregrasp_gate_immediate_close
                and (not self._pregrasp_approved)
                and (min(grippers_before) >= 0.95)
                and (min(float(planned_action[6]), float(planned_action[13])) < 0.95)
            )
            if suppress_close:
                executed_action[6] = 1.0
                executed_action[13] = 1.0
                captured["planned_action"] = planned_action
                captured["pregrasp_close_suppressed"] = True
            captured["action"] = executed_action.copy()
            captured["action_type"] = keywords.get("action_type")
            return original_take_action(executed_action, *arguments, **keywords)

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
        if captured.get("pregrasp_close_suppressed"):
            row.update(
                host_action_gate="pregrasp_gripper_open_hold",
                planned_action=captured["planned_action"],
            )
        self._append_native_row(row)
        event = self._condition_event_update(old_condition, new_condition)
        if event is None and captured.get("pregrasp_close_suppressed"):
            event = {
                "type": "PRE_GRASP_REVIEW",
                "layer": "ACTION",
                "blocking": True,
                "evidence": {
                    "grasp_cycle": self._pregrasp_cycle,
                    "lift_recovery_active": self._lift_recovery_active,
                    "effective_lead_steps": 0,
                    "first_close_in_actions": 0,
                    "immediate_close_suppressed": True,
                    "planned_grippers": [
                        float(captured["planned_action"][6]),
                        float(captured["planned_action"][13]),
                    ],
                    "executed_grippers": [1.0, 1.0],
                    "pending_actions": len(self.model.pending_actions),
                },
            }
        if event is None:
            event = self._operation_event()
        if event is None and self._probation_remaining > 0:
            self._probation_remaining -= 1
            if self._probation_remaining == 0:
                event = {
                    "type": "GPT_RECOVERY_CHUNK_REVIEW"
                    if self._recovery_active
                    else "HANDOFF_PROBATION_REVIEW",
                    "layer": "ACTION",
                    "blocking": True,
                    "evidence": {"executed_system0_actions": 2},
                }
        return (row, event)

    def run_until_event(self, *, request_id: str, reason: str) -> dict[str, Any]:
        if not self.started or self.finished:
            raise RuntimeError("Episode is not active")
        prior_event = dict(self.current_event or {})
        self._record_review(
            request_id=request_id,
            decision="continue_system0_until_event",
            reason=reason,
        )
        if prior_event.get("type") == "PRE_GRASP_REVIEW":
            self._pregrasp_approved = True
            self._closed_seen = False
            self._closure_step = None
            self._closure_z = None
            self._post_lift_reviewed = False
            self._post_release_reviewed = False
        if (
            self._recovery_active
            or prior_event.get("type") == "GPT_ACTION_HANDOFF_REVIEW"
        ):
            self._probation_remaining = 2
            self._must_handoff_after_pregrasp_lift = False
        start = int(self.task.take_action_cnt)
        segment = {
            "segment": len(self.segments),
            "source": "SYSTEM0_POLICY",
            "intervention_layer": None,
            "start_step": start,
            "requested_steps": "until_supervisor_event",
            "reason": reason,
            "review_event_before": prior_event,
            "subtask_before": self._condition_summary(),
            "steps": [],
        }
        event = None
        while not self._terminal() and event is None:
            (row, event) = self._execute_system0_step()
            segment["steps"].append(row)
        segment.update(
            end_step=int(self.task.take_action_cnt),
            executed_steps=int(self.task.take_action_cnt) - start,
            subtask_after=self._condition_summary(),
            supervisor_event=event,
            terminal=self._terminal(),
        )
        self.segments.append(segment)
        write_json(self.output / "segments.json", self.segments)
        if self._terminal():
            return {"result": self._finish("native_terminal"), "packet": None}
        self._next_event = event
        return {"result": None, "packet": self.publish(str(event["type"]).lower())}

    def run_gpt_eef(self, response: dict[str, Any]) -> dict[str, Any]:
        if self._must_handoff_after_pregrasp_lift:
            raise ValueError(
                "The configured PRE_GRASP recovery is complete and awaits System0 handoff; another GPT EEF action is unavailable in this state."
            )
        if (
            self.pregrasp_recovery == "lift_handoff"
            and (self.current_event or {}).get("type") == "PRE_GRASP_REVIEW"
        ):
            current = self.packet["current_eef"]
            if int(response.get("steps", 0)) != self.pregrasp_lift_ack_steps:
                raise ValueError(
                    f"Configured PRE_GRASP recovery requires exactly {self.pregrasp_lift_ack_steps} ACK(s)"
                )
            for arm in ("left", "right"):
                target = response["target"][arm]
                current_position = np.asarray(
                    current[arm]["position"], dtype=np.float64
                )
                target_position = np.asarray(target["position"], dtype=np.float64)
                delta = target_position - current_position
                if abs(float(delta[0])) > 1e-06 or abs(float(delta[1])) > 1e-06:
                    raise ValueError(
                        "Configured PRE_GRASP recovery rejects lateral displacement"
                    )
                if not 0.02 <= float(delta[2]) <= 0.05:
                    raise ValueError(
                        "Configured PRE_GRASP recovery requires a native-EEF z increment in [0.02, 0.05] m"
                    )
                if not np.allclose(
                    np.asarray(target["quaternion_wxyz"], dtype=np.float64),
                    np.asarray(current[arm]["quaternion_wxyz"], dtype=np.float64),
                    atol=1e-06,
                    rtol=0.0,
                ):
                    raise ValueError(
                        "Configured PRE_GRASP recovery requires unchanged EEF orientation"
                    )
                if bool(target["gripper_closed"]):
                    raise ValueError(
                        "Configured PRE_GRASP recovery requires open gripper commands"
                    )
        from event_trigger.policy_agent.robodojo.robodojo_server.gpt_only_client import (
            validate_action,
        )

        validate_action(
            {
                "request_id": response["request_id"],
                "mode": "eef",
                "steps": response["steps"],
                "reason": response["reason"],
                "target": response["target"],
            },
            dict(self.packet, current_eef=self.packet["current_eef"]),
        )
        prior_event = dict(self.current_event or {})
        self._record_review(
            request_id=str(response.get("request_id", "")),
            decision="gpt_eef",
            reason=str(response.get("reason", "")),
        )
        self._pregrasp_approved = False
        self._closed_seen = False
        self._closure_step = None
        self._closure_z = None
        self._post_lift_reviewed = False
        self._post_release_reviewed = False
        enters_persistent_recovery = (
            prior_event.get("type") == "POST_GRASP_FIRST_LIFT_REVIEW"
        )
        if not self._recovery_active and enters_persistent_recovery:
            self._recovery_active = True
            self._recovery_started_step = int(self.task.take_action_cnt)
            condition = self._condition_summary()
            self._recovery_subtask = (
                None if condition is None else str(condition["current_subtask"])
            )
        if self._recovery_active:
            self._recovery_segments += 1
        self._next_event = {
            "type": "GPT_RECOVERY_REVIEW"
            if self._recovery_active
            else "GPT_ACTION_HANDOFF_REVIEW",
            "layer": "ACTION",
            "blocking": True,
            "evidence": {
                "source": "bounded_gpt_action_ack",
                "recovery_active": self._recovery_active,
                "recovery_started_from_event": prior_event.get("type"),
                "handoff_allowed_only_after_subtask_completion": self._recovery_active,
            },
        }
        before_step = int(self.task.take_action_cnt)
        try:
            return super().run_gpt_eef(response)
        except Exception:
            if int(self.task.take_action_cnt) == before_step:
                request_id = str(response.get("request_id", ""))
                if self.reviews and self.reviews[-1].get("request_id") == request_id:
                    self.reviews.pop()
                    if (
                        self.history
                        and self.history[-1].get("request_id") == request_id
                    ):
                        self.history.pop()
                    self._resolved_request_ids.discard(request_id)
                    write_json(self.output / "reviews.json", self.reviews)
                    write_json(self.output / "history.json", self.history)
            raise

    def run_pregrasp_lift(
        self, *, request_id: str, reason: str, lift_m: float
    ) -> dict[str, Any]:
        if self.pregrasp_recovery != "lift_handoff":
            raise ValueError(
                "This rollout is not configured for the recovery-and-handoff operation"
            )
        if (self.current_event or {}).get("type") != "PRE_GRASP_REVIEW":
            raise ValueError(
                "The configured recovery-and-handoff operation is only valid at PRE_GRASP_REVIEW"
            )
        if not 0.02 <= float(lift_m) <= 0.05:
            raise ValueError(
                "The configured recovery magnitude must be in [0.02, 0.05] m"
            )
        target = {}
        for arm in ("left", "right"):
            current = self.packet["current_eef"][arm]
            position = list(current["position"])
            position[2] = float(position[2]) + float(lift_m)
            target[arm] = {
                "position": position,
                "quaternion_wxyz": list(current["quaternion_wxyz"]),
                "gripper_closed": False,
            }
        response = {
            "request_id": request_id,
            "intervention_layer": "ACTION",
            "steps": self.pregrasp_lift_ack_steps,
            "reason": reason,
            "target": target,
        }
        reply = self.run_gpt_eef(response)
        self._must_handoff_after_pregrasp_lift = True
        self._lift_recovery_active = True
        return reply

    def complete_recovery_and_handoff(
        self, *, request_id: str, reason: str
    ) -> dict[str, Any]:
        if not self._recovery_active:
            raise ValueError("GPT recovery is not active")
        self._record_review(
            request_id=request_id,
            decision="complete_recovery_and_handoff",
            reason=reason,
        )
        completed_subtask = self._recovery_subtask
        self._recovery_active = False
        self._recovery_started_step = None
        self._recovery_subtask = None
        self._recovery_segments = 0
        self.history[-1]["result"] = {
            "source": "OWNERSHIP_TRANSITION",
            "executed_steps": 0,
            "step_after": int(self.task.take_action_cnt),
            "native_success_after": bool(self.task.eval_success),
            "completed_subtask": completed_subtask,
            "normal_event_triggers_restored": True,
        }
        write_json(self.output / "history.json", self.history)
        self._next_event = {
            "type": "RECOVERY_COMPLETION_HANDOFF",
            "layer": "SUBTASK",
            "blocking": True,
            "evidence": {
                "completed_subtask": completed_subtask,
                "completion_reason": reason,
                "normal_event_triggers_restored": True,
            },
        }
        return {"result": None, "packet": self.publish("recovery_completion_handoff")}

    def stop_with_review(self, *, request_id: str, reason: str) -> dict[str, Any]:
        self._record_review(
            request_id=request_id, decision="stop_unrecoverable", reason=reason
        )
        return self.stop(reason)

    def _finish(self, reason: str, *, early_stop: bool = False) -> dict[str, Any]:
        self._finalize_pending_history()
        result = super()._finish(reason, early_stop=early_stop)
        result.update(
            {
                "schema": "system0_gpt_event_driven.result.v1",
                "supervisor_schedule": "event-driven",
                "fixed_periodic_reviews": False,
                "gpt_reviews": len(self.reviews),
                "pregrasp_review_enabled": True,
                "recovery_completed_before_handoff": not self._recovery_active,
            }
        )
        write_json(self.output / "reviews.json", self.reviews)
        if self.history and self.history[-1].get("result") is None:
            self.history[-1]["result"] = {
                "source": "NO_ACTION",
                "executed_steps": 0,
                "step_after": int(self.task.take_action_cnt),
                "native_success_after": bool(self.task.eval_success),
                "terminal_result": result,
            }
        write_json(self.output / "history.json", self.history)
        write_json(self.output / "result.json", result)
        return result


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
                "supervisor_event",
                "images",
                "current_eef",
                "system05",
                "system0",
                "system0_proposal",
                "last_segment",
                "history_path",
                "notes_path",
                "previous_observation",
                "previous_result",
                "control_phase",
                "recovery",
                "native_success",
                "truncated",
                "request_id",
            )
        },
        "result": result,
    }
