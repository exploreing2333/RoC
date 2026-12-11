from __future__ import annotations
import argparse
import json
from pathlib import Path
import socket
from typing import Any
import numpy as np
from event_trigger.engine.combined_session import (
    DEFAULT_CHECKPOINT,
    DEFAULT_PROGRESS_CONFIG,
    DEFAULT_RUN_DIR,
    _json_default,
    send,
    write_json,
)
from event_trigger.engine.event_session import EventDrivenSession, brief


class SubtaskCommitSession(EventDrivenSession):
    """System05 proposal/commit arbiter implementing the subtask lifecycle protocol."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            pregrasp_lead_steps=8,
            pregrasp_handoff_lead_steps=8,
            pregrasp_recovery="free_eef",
            pregrasp_lift_ack_steps=1,
            pregrasp_gate_immediate_close=False,
            **kwargs,
        )
        self._announced_transition_ids: set[str] = set()

    def setup(self) -> dict[str, Any]:
        packet = super().setup()
        self.model.enable_transactional_subtask_commit()
        manifest_path = self.output / "combined_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(
            {
                "schema": "system0_gpt_subtask_commit.v2",
                "supervisor_schedule": "NORMAL: review only pending System05 subtask submissions; RECOVERY: review at complete System0 chunk boundaries",
                "semantic_supervision": "transactional System05 propose/commit; observation cursor advances while semantic state remains committed",
                "pregrasp_review": {"enabled": False},
                "recovery_protocol": {
                    "entry": "GPT veto/defer at SUBTASK_SUBMISSION_REVIEW",
                    "student_review_unit": "one complete remaining/full System0 chunk",
                    "exit": "atomic approval and commit of the pending successor subtask",
                    "after_exit": "no chunk GPT reviews until the next System05 submission",
                },
                "unrecoverable_visual_rule": "stop when an object visibly leaves the table/workspace and is absent from all views without carriage evidence",
            }
        )
        write_json(manifest_path, manifest)
        packet["protocol"] = manifest["supervisor_schedule"]
        packet["pending_transition"] = None
        packet["subtask_intervention"] = "transactional propose/commit authority"
        packet["allowed_decisions"] = [
            "continue_system0_until_subtask_submission",
            "stop_unrecoverable",
        ]
        self._rewrite_packet(packet)
        return packet

    def _rewrite_packet(self, packet: dict[str, Any]) -> None:
        write_json(self.output / "latest.json", packet)
        if self.observation_index:
            write_json(
                self.output
                / "observations"
                / f"{self.observation_index - 1:04d}"
                / "observation.json",
                packet,
            )

    def _pending_transition(self) -> dict[str, Any] | None:
        pending = self.model.pending_subtask_transition()
        return None if pending is None else dict(pending)

    def publish(self, reason: str) -> dict[str, Any]:
        packet = super().publish(reason)
        event_type = str(packet["supervisor_event"]["type"])
        pending = self._pending_transition()
        packet.update(
            protocol="subtask-commit-v2: sparse submission review; dense only while a vetoed submission is recovering",
            pending_transition=pending,
            subtask_intervention="transactional propose/commit authority",
        )
        if event_type == "SUBTASK_SUBMISSION_REVIEW":
            packet["allowed_decisions"] = [
                "approve_subtask_commit",
                "enter_subtask_recovery",
                "stop_unrecoverable",
            ]
        elif self._recovery_active:
            packet["allowed_decisions"] = [
                "continue_one_system0_chunk",
                "gpt_eef",
                "approve_subtask_commit",
                "stop_unrecoverable",
            ]
        else:
            packet["allowed_decisions"] = [
                "continue_system0_until_subtask_submission",
                "stop_unrecoverable",
            ]
        packet["control_phase"] = (
            "SUBTASK_RECOVERY_CHUNK_REVIEW"
            if self._recovery_active
            else "NORMAL_UNTIL_SUBTASK_SUBMISSION"
        )
        packet["recovery"]["handoff_rule"] = (
            "Dense chunk review ends only when GPT approves and the pending successor is atomically committed. After commit, do not review chunks."
        )
        self.packet = packet
        self._rewrite_packet(packet)
        return packet

    def _submission_event(self) -> dict[str, Any] | None:
        pending = self._pending_transition()
        if pending is None or self._recovery_active:
            return None
        proposal_id = str(pending["proposal_id"])
        if proposal_id in self._announced_transition_ids:
            return None
        from .press_routine import defer_same_label

        if defer_same_label(self, pending):
            return None
        self._announced_transition_ids.add(proposal_id)
        return {
            "type": "SUBTASK_SUBMISSION_REVIEW",
            "layer": "SUBTASK",
            "blocking": True,
            "evidence": {
                "proposal_id": proposal_id,
                "from_committed_idx": pending["from_committed_idx"],
                "to_committed_idx": pending["to_committed_idx"],
                "from_subtask": pending["from_subtask"],
                "candidate_subtask": pending["candidate_subtask"],
                "semantic_state_mutated": False,
                "observation_cursor_continues": True,
            },
        }

    def _condition_event_update(self, old_condition, new_condition):
        del old_condition, new_condition
        return self._submission_event()

    def _operation_event(self):
        return None

    def run_until_event(self, *, request_id: str, reason: str) -> dict[str, Any]:
        if not self.started or self.finished:
            raise RuntimeError("Episode is not active")
        prior_event = dict(self.current_event or {})
        if prior_event.get("type") == "SUBTASK_SUBMISSION_REVIEW":
            raise ValueError(
                "Resolve the pending submission with approve_subtask_commit or enter_subtask_recovery"
            )
        self._record_review(
            request_id=request_id,
            decision="continue_one_system0_chunk"
            if self._recovery_active
            else "continue_system0_until_subtask_submission",
            reason=reason,
        )
        start = int(self.task.take_action_cnt)
        if self._recovery_active and (not self.model.pending_actions):
            self._prepare_fresh_system0_proposal()
        recovery_budget = (
            len(self.model.pending_actions) if self._recovery_active else None
        )
        if self._recovery_active and (not recovery_budget):
            raise RuntimeError("Recovery chunk has no System0 proposal")
        segment = {
            "segment": len(self.segments),
            "source": "SYSTEM0_POLICY",
            "intervention_layer": None,
            "start_step": start,
            "requested_steps": recovery_budget
            if self._recovery_active
            else "until_subtask_submission",
            "reason": reason,
            "review_event_before": prior_event,
            "subtask_before": self._condition_summary(),
            "steps": [],
        }
        event = None
        while not self._terminal() and event is None:
            (row, candidate_event) = self._execute_system0_step()
            segment["steps"].append(row)
            if self._recovery_active:
                if len(segment["steps"]) >= int(recovery_budget):
                    if not self.model.pending_actions:
                        self._prepare_fresh_system0_proposal()
                    event = {
                        "type": "RECOVERY_CHUNK_REVIEW",
                        "layer": "ACTION",
                        "blocking": True,
                        "evidence": {
                            "executed_system0_actions": len(segment["steps"]),
                            "pending_transition": self._pending_transition(),
                            "next_chunk_actions": len(self.model.pending_actions),
                        },
                    }
            else:
                event = candidate_event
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

    def enter_subtask_recovery(self, *, request_id: str, reason: str) -> dict[str, Any]:
        if (self.current_event or {}).get("type") != "SUBTASK_SUBMISSION_REVIEW":
            raise ValueError("Recovery can start only at a subtask submission review")
        pending = self._pending_transition()
        if pending is None:
            raise RuntimeError("No subtask transition is pending")
        self._record_review(
            request_id=request_id, decision="enter_subtask_recovery", reason=reason
        )
        self._recovery_active = True
        self._recovery_started_step = int(self.task.take_action_cnt)
        current = self._condition_summary()
        self._recovery_subtask = None if current is None else current["current_subtask"]
        self._recovery_segments = 0
        self.history[-1]["result"] = {
            "source": "OWNERSHIP_TRANSITION",
            "executed_steps": 0,
            "step_after": int(self.task.take_action_cnt),
            "native_success_after": bool(self.task.eval_success),
            "pending_proposal_id": pending["proposal_id"],
            "semantic_commit_blocked": True,
        }
        write_json(self.output / "history.json", self.history)
        self._next_event = {
            "type": "TRANSITION_RECOVERY_STARTED",
            "layer": "SUBTASK",
            "blocking": True,
            "evidence": {
                "proposal_id": pending["proposal_id"],
                "active_subtask_preserved": self._recovery_subtask,
                "candidate_subtask": pending["candidate_subtask"],
            },
        }
        return {"result": None, "packet": self.publish("transition_recovery_started")}

    def _replan_from_ingested_observation(self, condition) -> None:
        """Replan after commit when proposal preview already ingested this frame."""
        if self.model.pending_actions or self._system0_preview_prepared_for is not None:
            raise RuntimeError(
                "Replan-from-ingested requires an empty unprepared queue"
            )
        before_native = int(self.task.take_action_cnt)
        before_model = int(self.model.step_count)
        captured: dict[str, Any] = {}
        original_take_action = self.task.take_action
        original_record = self.model._record_observation
        original_collect = self.model._collect_completed_progress
        original_submit = self.model._submit_progress
        original_condition = self.model._condition_for_replan

        def preview_take_action(action, *arguments, **keywords):
            captured["action"] = np.asarray(action, dtype=np.float32).copy()

        self.task.take_action = preview_take_action
        self.model._record_observation = lambda observation: None
        self.model._collect_completed_progress = lambda: False
        self.model._submit_progress = lambda instruction, is_replan: None
        self.model._condition_for_replan = lambda progress_due: condition
        try:
            self.model.step(self.task, self._raw_observation())
        finally:
            self.task.take_action = original_take_action
            self.model._record_observation = original_record
            self.model._collect_completed_progress = original_collect
            self.model._submit_progress = original_submit
            self.model._condition_for_replan = original_condition
        if int(self.task.take_action_cnt) != before_native:
            raise RuntimeError("Replan preview unexpectedly advanced the simulator")
        action = captured.get("action")
        if action is None or int(self.model.step_count) != before_model + 1:
            raise RuntimeError("Replan preview failed to capture one action")
        self.model.step_count = before_model
        self.model.pending_actions.appendleft(action)
        self._system0_preview_prepared_for = (before_native, before_model)
        self._discarded_prepared_observation = False

    def approve_subtask_commit(self, *, request_id: str, reason: str) -> dict[str, Any]:
        pending = self._pending_transition()
        if pending is None:
            raise RuntimeError("No subtask transition is pending")
        self._record_review(
            request_id=request_id, decision="approve_subtask_commit", reason=reason
        )
        discarded = self._discard_system0_suffix()
        ingested_current = bool(self._discarded_prepared_observation)
        self._sync_semantic_source_history()
        condition = self.model.commit_pending_subtask_transition(
            proposal_id=str(pending["proposal_id"]),
            instruction=str(self.task.get_instruction()),
        )
        if ingested_current:
            self._replan_from_ingested_observation(condition)
        else:
            self._prepare_fresh_system0_proposal()
        previous_subtask = self._recovery_subtask or pending["from_subtask"]
        self._recovery_active = False
        self._recovery_started_step = None
        self._recovery_subtask = None
        self._recovery_segments = 0
        self.history[-1]["result"] = {
            "source": "SUBTASK_COMMIT",
            "executed_steps": 0,
            "step_after": int(self.task.take_action_cnt),
            "native_success_after": bool(self.task.eval_success),
            "proposal_id": pending["proposal_id"],
            "discarded_system0_suffix": discarded,
            "from_subtask": previous_subtask,
            "to_subtask": str(condition.current_subtask),
            "committed_idx": int(condition.planner_committed_idx),
            "dense_chunk_reviews_disabled": True,
        }
        self.interventions.append(
            {
                "intervention_id": len(self.interventions),
                "at_step": int(self.task.take_action_cnt),
                "layer": "SUBTASK",
                "decision": "approve_subtask_commit",
                "reason": reason,
                "proposal_id": pending["proposal_id"],
            }
        )
        write_json(self.output / "history.json", self.history)
        write_json(self.output / "interventions.json", self.interventions)
        self._next_event = {
            "type": "SUBTASK_COMMIT_HANDOFF",
            "layer": "SUBTASK",
            "blocking": True,
            "evidence": {
                "proposal_id": pending["proposal_id"],
                "committed_idx": int(condition.planner_committed_idx),
                "committed_subtask": str(condition.current_subtask),
                "dense_chunk_reviews_disabled": True,
            },
        }
        return {"result": None, "packet": self.publish("subtask_commit_handoff")}

    def run_gpt_eef(self, response: dict[str, Any]) -> dict[str, Any]:
        if not self._recovery_active:
            raise ValueError(
                "GPT EEF is allowed only after a subtask submission was vetoed"
            )
        return super().run_gpt_eef(response)

    def _finish(self, reason: str, *, early_stop: bool = False) -> dict[str, Any]:
        result = super()._finish(reason, early_stop=early_stop)
        result.update(
            schema="system0_gpt_subtask_commit.result.v2",
            supervisor_schedule="subtask submission sparse; complete chunks in recovery",
            pregrasp_review_enabled=False,
            pending_transition=self._pending_transition(),
        )
        write_json(self.output / "result.json", result)
        return result
