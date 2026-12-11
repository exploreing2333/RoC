from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import time
import uuid
import json
import math
import numpy as np
from event_trigger.engine.combined_session import CombinedSession, write_json
from event_trigger.engine.event_session import EventDrivenSession
from event_trigger.engine.subtask_transactions import SubtaskCommitSession


class ThreeEventDirectSession(SubtaskCommitSession):
    def __init__(
        self,
        *args,
        policy_notes: Path | None = None,
        full_goal_ownership: bool = False,
        deliver_system0_history: bool | None = None,
        index_system0_history: bool = False,
        system0_edge_continuation_steps: int = 0,
        require_initial_joint_return: bool = False,
        require_verified_preclosure: bool = False,
        direct_grasp: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.full_goal_ownership = bool(full_goal_ownership)
        self.deliver_system0_history = (
            not self.full_goal_ownership
            if deliver_system0_history is None
            else bool(deliver_system0_history)
        )
        self.index_system0_history = bool(index_system0_history)
        if self.index_system0_history and (not self.deliver_system0_history):
            raise ValueError(
                "Indexed SYSTEM0 history requires raw SYSTEM0 history delivery"
            )
        self.system0_edge_continuation_steps = int(system0_edge_continuation_steps)
        if self.system0_edge_continuation_steps < 0:
            raise ValueError("SYSTEM0 edge continuation steps must be non-negative")
        if self.system0_edge_continuation_steps and (not self.index_system0_history):
            raise ValueError(
                "SYSTEM0 edge continuations require indexed SYSTEM0 history"
            )
        self.require_initial_joint_return = bool(require_initial_joint_return)
        self.require_verified_preclosure = bool(require_verified_preclosure)
        self.direct_grasp = bool(direct_grasp)
        self.owner = "system0"
        self.owner_epoch = 0
        self.semantic_version = 0
        self.takeover = None
        self.takeovers = []
        self.recovery_handoffs = []
        self.completion_events = []
        self.semantic_patches = []
        self.policy_notes = policy_notes
        self._chunk_serial = 0
        self._approved_closures = set()
        self._progress_consumed = 0
        self._trend_identity = None
        self._trend_source = None
        self._trend_start = 0
        self._trend_raw = []
        self._trend_smooth = []
        self._trend_streaks = {}
        self._trend_latched = set()
        self._trend_last_reviewed_chunk = {}
        self._last_ingested_identity = None
        self._direct_release_clearance = {}
        self._direct_lateral_shortfall = {}
        self._direct_motion_feedback = {}
        self._direct_clearance_required_m = 0.035
        self._direct_gripper_command_feedback = {}
        self._direct_gripper_settle = {}
        self._direct_gripper_min_stationary_steps = 10
        self._direct_gripper_stationary_position_m = 0.002
        self._direct_gripper_stationary_angle_rad = 0.02
        self._system0_experience = []
        self._system0_history_delivered = 0
        self._system0_index_delivered_takeover_id = None
        self._initial_arm_qpos = None
        self._initial_joint_return_status = None

    @property
    def _system0_experience_root(self):
        return self.output / "system0_experience"

    @property
    def _system0_experience_manifest(self):
        return self._system0_experience_root / "manifest.json"

    @property
    def _system0_experience_index_path(self):
        return self._system0_experience_root / "mechanical_index.json"

    def _system0_observation_snapshot(self):
        """Copy the permitted robot/RGB observation at one real ACK boundary."""
        return dict(
            step_id=int(self.task.take_action_cnt),
            current_state=np.asarray(self.native.last_obs["states"]).copy(),
            current_eef=self._eef_summary(),
            images={
                camera: np.asarray(self.native.last_obs[camera]).copy()
                for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            },
        )

    @staticmethod
    def _eef_motion(before, after):
        result = {}
        for arm in ("left", "right"):
            p0 = np.asarray(before[arm]["position"], dtype=np.float64)
            p1 = np.asarray(after[arm]["position"], dtype=np.float64)
            q0 = np.asarray(before[arm]["quaternion_wxyz"], dtype=np.float64)
            q1 = np.asarray(after[arm]["quaternion_wxyz"], dtype=np.float64)
            q0 /= max(np.linalg.norm(q0), 1e-12)
            q1 /= max(np.linalg.norm(q1), 1e-12)
            angle = 2.0 * math.acos(float(np.clip(abs(np.dot(q0, q1)), -1.0, 1.0)))
            result[arm] = dict(
                position_delta_m=(p1 - p0).tolist(),
                position_distance_m=float(np.linalg.norm(p1 - p0)),
                orientation_angle_rad=angle,
            )
        return result

    def _record_system0_experience(self, *, row, before):
        """Save an unlabeled observation-action-observation transition."""
        if self.owner != "system0" or self.native is None:
            return
        step = int(self.task.take_action_cnt)
        existing = next(
            (
                item
                for item in self._system0_experience
                if int(item["after_step_id"]) == step
            ),
            None,
        )
        if existing is not None:
            return
        directory = self._system0_experience_root / "transitions" / f"step_{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        after = self._system0_observation_snapshot()
        (before_images, after_images) = ([], [])
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            before_path = directory / f"before_{camera}.png"
            after_path = directory / f"after_{camera}.png"
            self._save_rgb(before_path, before["images"][camera])
            self._save_rgb(after_path, after["images"][camera])
            before_images.append(dict(camera=camera, path=str(before_path)))
            after_images.append(dict(camera=camera, path=str(after_path)))
        action = row.get("action")
        if action is None:
            return
        commanded = [float(action[6]), float(action[13])]
        entry = dict(
            transition_id=f"system0_transition_{int(before['step_id']):06d}_{step:06d}",
            before_step_id=int(before["step_id"]),
            after_step_id=step,
            model_step=int(self.model.step_count),
            before_images=before_images,
            after_images=after_images,
            before_state=np.asarray(before["current_state"]).tolist(),
            after_state=np.asarray(after["current_state"]).tolist(),
            before_eef=before["current_eef"],
            after_eef=after["current_eef"],
            measured_eef_motion=self._eef_motion(
                before["current_eef"], after["current_eef"]
            ),
            executed_system0_action=action,
            action_type=row.get("action_type"),
            commanded_grippers=commanded,
            interpretation="raw same-episode motion calibration only: compare before/after RGB with measured EEF motion and the executed System0 action",
        )
        self._system0_experience.append(entry)
        self._system0_experience.sort(key=lambda item: int(item["after_step_id"]))
        self._write_system0_experience_manifest()

    def _record_system0_step_experience(self, row, before):
        if not self.deliver_system0_history:
            return
        action = row.get("action")
        if action is None:
            return
        self._record_system0_experience(row=row, before=before)

    def _write_system0_experience_manifest(self):
        write_json(
            self._system0_experience_manifest,
            dict(
                schema="system0.same_episode_action_image_history.v6",
                seed=self.seed,
                current_episode_only=True,
                object_ground_truth_used=False,
                reward_used=False,
                outcome_labels_used=False,
                coverage="every executed System0 action before GPT takeover",
                ordering="strict execution order",
                interpretation="Complete raw observation-action-observation history. Every transition is delivered once, in order, into the same persistent GPT conversation that later contains GPT direct actions. System0 actions and gripper commands remain raw; no transition is selected, omitted, or assigned an outcome or semantic label. These records are not object locations or current action targets.",
                transitions=self._system0_experience,
            ),
        )
        if self.index_system0_history:
            write_json(
                self._system0_experience_index_path, self._system0_experience_index()
            )

    @staticmethod
    def _compact_system0_transition(entry):
        """Raw policy transition delivered to GPT without semantic annotations."""
        return dict(
            transition_id=entry["transition_id"],
            before_step_id=entry["before_step_id"],
            after_step_id=entry["after_step_id"],
            executed_system0_action=entry["executed_system0_action"],
            action_type=entry["action_type"],
            before_eef=entry["before_eef"],
            after_eef=entry["after_eef"],
            measured_eef_motion=entry["measured_eef_motion"],
            before_images=entry["before_images"],
            after_images=entry["after_images"],
        )

    @staticmethod
    def _system0_history_delta_images(entries, *, current_step):
        """Return every new post-action RGB in temporal order.

        The prior packet already put the first transition's before observation
        in the persistent conversation.  Consecutive transitions share the
        previous after observation.  The normal three current images represent
        the final after observation, so avoid attaching that frame twice.
        """
        images = []
        for entry in entries:
            if int(entry["after_step_id"]) == int(current_step):
                continue
            for item in entry["after_images"]:
                images.append(
                    dict(
                        camera=f"policy_history_step_{int(entry['after_step_id']):06d}_{item['camera']}",
                        source_camera=item["camera"],
                        path=item["path"],
                        role="same_episode_system0_post_action_observation",
                        transition_id=entry["transition_id"],
                        after_step_id=int(entry["after_step_id"]),
                    )
                )
        return images

    def _system0_experience_summary(self, *, delta_start=None):
        start = (
            self._system0_history_delivered if delta_start is None else int(delta_start)
        )
        delta = self._system0_experience[start:]
        return dict(
            schema="system0.same_episode_action_image_history.summary.v6",
            manifest_path=str(self._system0_experience_manifest),
            transition_count=len(self._system0_experience),
            transition_ids=[item["transition_id"] for item in self._system0_experience],
            delivered_before_this_packet=start,
            delta_sequence=[self._compact_system0_transition(item) for item in delta],
            delta_transition_ids=[item["transition_id"] for item in delta],
            delivered_after_this_packet=len(self._system0_experience),
            current_episode_only=True,
            object_ground_truth_used=False,
            reward_used=False,
            outcome_labels_used=False,
            selection="none; every transition is delivered once in strict execution order",
            input_contract="The persistent GPT conversation already contains the observation before the first delta transition. Read delta_sequence and the ordered policy_history_step_* image attachments as raw prior policy history: observation -> executed System0 action -> measured ACK/next observation. The normal cam_high/cam_left_wrist/cam_right_wrist attachments at the end are the current observation. GPT-authored actions and their returned observations continue in this same conversation after takeover.",
            use="Use the complete same-episode observation/action/ACK history to understand the relationship between commands and visible motion. It supplies control experience, not labeled demonstrations. Choose current targets from current RGB and current measured EEF.",
        )

    @staticmethod
    def _mechanical_index_transition(entry):
        """Small raw transition reference for deterministic mechanical anchors."""
        return dict(
            transition_id=entry["transition_id"],
            before_step_id=int(entry["before_step_id"]),
            after_step_id=int(entry["after_step_id"]),
            executed_system0_action=entry["executed_system0_action"],
            before_eef=entry["before_eef"],
            after_eef=entry["after_eef"],
            measured_eef_motion=entry["measured_eef_motion"],
            before_images=entry["before_images"],
            after_images=entry["after_images"],
        )

    def _system0_experience_index(self):
        """Index raw SYSTEM0 history by time and robot command edges, without labels.

        The index is deliberately blind to task state and pixels. Selection is
        based only on fixed time spacing and gripper command threshold crossings.
        Full raw history remains in the manifest and persistent conversation.
        """
        entries = list(self._system0_experience)
        edges = []
        distances = {arm: [] for arm in ("left", "right")}
        rotations = {arm: [] for arm in ("left", "right")}
        axis_abs = {arm: [[], [], []] for arm in ("left", "right")}
        for entry_index, entry in enumerate(entries):
            for arm_index, arm in enumerate(("left", "right")):
                motion = entry["measured_eef_motion"][arm]
                distances[arm].append(float(motion["position_distance_m"]))
                rotations[arm].append(float(motion["orientation_angle_rad"]))
                for axis, value in enumerate(motion["position_delta_m"]):
                    axis_abs[arm][axis].append(abs(float(value)))
                before = float(entry["before_eef"][arm]["gripper_opening_command"])
                after = float(entry["commanded_grippers"][arm_index])
                (before_side, after_side) = (before >= 0.5, after >= 0.5)
                if before_side != after_side:
                    anchor = self._mechanical_index_transition(entry)
                    anchor.update(
                        arm=arm,
                        command_edge="above_to_below_0.5"
                        if before_side
                        else "below_to_above_0.5",
                        command_before=before,
                        command_after=after,
                    )
                    if self.system0_edge_continuation_steps:
                        following = entries[
                            entry_index + 1 : entry_index
                            + 1
                            + self.system0_edge_continuation_steps
                        ]
                        anchor["post_edge_sequence"] = [
                            self._mechanical_index_transition(item)
                            for item in following
                        ]
                        anchor["post_edge_sequence_contract"] = (
                            "Ordered raw transitions immediately after the command edge. No contact, grasp, success or failure is asserted. Inspect their RGB and measured EEF motion before deciding whether the edge is useful embodiment experience."
                        )
                    edges.append(anchor)

        def distribution(values):
            if not values:
                return dict(count=0, median=0.0, p90=0.0, maximum=0.0)
            array = np.asarray(values, dtype=np.float64)
            return dict(
                count=len(values),
                median=float(np.median(array)),
                p90=float(np.quantile(array, 0.9)),
                maximum=float(np.max(array)),
            )

        anchors = []
        for index, entry in enumerate(entries):
            if index == 0 or (index + 1) % 32 == 0 or index == len(entries) - 1:
                anchors.append(self._mechanical_index_transition(entry))
        motion_scale = {}
        for arm in ("left", "right"):
            motion_scale[arm] = dict(
                position_distance_m=distribution(distances[arm]),
                orientation_angle_rad=distribution(rotations[arm]),
                absolute_position_delta_m={
                    axis: distribution(axis_abs[arm][number])
                    for (number, axis) in enumerate(("x", "y", "z"))
                },
            )
        return dict(
            schema="system0.same_episode_mechanical_index.v2"
            if self.system0_edge_continuation_steps
            else "system0.same_episode_mechanical_index.v1",
            manifest_path=str(self._system0_experience_manifest),
            index_path=str(self._system0_experience_index_path),
            transition_count=len(entries),
            current_episode_only=True,
            object_ground_truth_used=False,
            reward_used=False,
            outcome_labels_used=False,
            selection=f"fixed stride 32 plus raw gripper-command crossings at 0.5; each crossing has the next {self.system0_edge_continuation_steps} raw transitions when enabled; no image, task-state or outcome based selection",
            interpretation="Navigation index over the complete raw current-episode history. A gripper command edge is not contact or grasp evidence. Inspect the ordered post-edge RGB sequence before using an edge as embodiment experience; infer co-motion or non-co-motion yourself without labels. Choose current targets from the latest RGB.",
            edge_continuation_steps=self.system0_edge_continuation_steps,
            motion_scale=motion_scale,
            gripper_command_edges=edges,
            fixed_stride_anchors=anchors,
        )

    def _system0_index_packet(self):
        takeover_id = (
            None if self.takeover is None else self.takeover.get("takeover_id")
        )
        deliver_full = (
            self.owner == "gpt"
            and takeover_id is not None
            and (takeover_id != self._system0_index_delivered_takeover_id)
        )
        if deliver_full:
            self._system0_index_delivered_takeover_id = takeover_id
            return self._system0_experience_index()
        return dict(
            schema="system0.same_episode_mechanical_index.reference.v1",
            index_path=str(self._system0_experience_index_path),
            transition_count=len(self._system0_experience),
            full_index_delivered_for_takeover=takeover_id is not None
            and takeover_id == self._system0_index_delivered_takeover_id,
            current_takeover_id=takeover_id,
            current_episode_only=True,
            object_ground_truth_used=False,
            reward_used=False,
            outcome_labels_used=False,
        )

    def setup(self):
        super().setup()
        measured_qpos = self.native.controller.entity.get_qpos().astype(float)
        self._initial_arm_qpos = {
            arm: measured_qpos[self.native.controller.ids[arm]].copy()
            for arm in ("left", "right")
        }
        self.pregrasp_gate_immediate_close = False
        self._prepare_fresh_system0_proposal()
        self._next_event = dict(
            type="INITIAL_REVIEW",
            layer="SUBTASK",
            blocking=True,
            evidence={"source": "native_initial_observation"},
        )
        packet = self.publish("three_event_initial_review")
        import json

        manifest = json.loads((self.output / "combined_manifest.json").read_text())
        manifest.update(
            schema="event_supervisor.v1"
            if self.full_goal_ownership
            else "event_supervisor.v2",
            trigger_classes=[
                "new_gripper_closure_in_chunk",
                "subtask_transition",
                "progress_anomaly",
            ],
            fixed_periodic_review=False,
            post_closure_first_lift_review=False,
            same_episode_system0_history_delivered=self.deliver_system0_history,
            same_episode_system0_history_indexed=self.index_system0_history,
            system0_edge_continuation_steps=self.system0_edge_continuation_steps,
            gpt_ownership_until_recovery_or_full_subtask_completion=not self.full_goal_ownership,
            same_subtask_recovery_handoff=not self.full_goal_ownership,
            system0_during_takeover=False,
            object_gt_used=False,
            completion_proof="GPT assessment of actual RGB/ACK; host verifies identity/references",
            progress_oscillation_rule="engineering starting point, not calibrated",
            persistent_progress_anomaly_rearm="worsening evidence or96 additional physical ACKs with unresolved anomaly",
            pregrasp_review={
                "scan": "entire valid chunk",
                "each_arm_independent": True,
            },
            semantic_supervision="transactional propose/commit plus externally evidenced state repair",
        )
        manifest["require_initial_joint_return_before_gpt_completion_handoff"] = (
            self.require_initial_joint_return
        )
        manifest["require_verified_open_approach_before_gpt_closure"] = (
            self.require_verified_preclosure
        )
        write_json(self.output / "combined_manifest.json", manifest)
        return packet

    def _prepare_fresh_system0_proposal(self):
        if self.owner == "gpt":
            return
        identity = (int(self.task.take_action_cnt), int(self.model.step_count))
        if identity == self._last_ingested_identity:
            self._replan_from_ingested_observation(
                self.model._latest_progress_condition
            )
            return
        super()._prepare_fresh_system0_proposal()
        self._last_ingested_identity = identity
        self._chunk_serial += 1

    def _replan_from_ingested_observation(self, condition):
        super()._replan_from_ingested_observation(condition)
        self._last_ingested_identity = (
            int(self.task.take_action_cnt),
            int(self.model.step_count),
        )
        self._chunk_serial += 1

    def _execute_system0_policy_step(self, raw_observation):
        identity = (int(self.task.take_action_cnt), int(self.model.step_count))
        super()._execute_system0_policy_step(raw_observation)
        self._last_ingested_identity = identity

    def _ingest_before_external_action(self):
        identity = (int(self.task.take_action_cnt), int(self.model.step_count))
        if identity == self._last_ingested_identity:
            return
        super()._ingest_before_external_action()
        self._last_ingested_identity = identity

    def _condition_summary(self):
        summary = super()._condition_summary()
        if summary is not None:
            condition = self.model._latest_progress_condition
            summary["approved_completed_subtasks"] = list(condition.execution_history)
            summary["semantic_version"] = self.semantic_version
            summary["instance_id"] = self._instance_id(summary)
        return summary

    def _instance_id(self, summary=None):
        summary = summary or super()._condition_summary()
        return (
            None
            if summary is None
            else f"s{self.semantic_version}_idx{summary['committed_idx']}"
        )

    def _system0_proposal_summary(self, directory):
        if self.direct_grasp:
            return None
        return super()._system0_proposal_summary(directory)

    def publish(self, reason):
        packet = EventDrivenSession.publish(self, reason)
        experience = None
        if self.deliver_system0_history:
            delta_start = self._system0_history_delivered
            delta_entries = self._system0_experience[delta_start:]
            experience = self._system0_experience_summary(delta_start=delta_start)
            current_images = list(packet.get("images", []))
            history_images = self._system0_history_delta_images(
                delta_entries, current_step=packet["step_id"]
            )
            packet["images"] = history_images + current_images
        pending = self._pending_transition()
        packet.update(
            protocol="three-events/full-subtask-exclusive-direct.v1"
            if self.full_goal_ownership
            else "three-events/recovery-or-completion-direct.v3",
            pending_transition=pending,
            subtask_intervention="transactional host authority",
            notes_path=str(self.policy_notes or self.output / "agent/NOTES.md"),
            semantic_version=self.semantic_version,
            owner_epoch=self.owner_epoch,
            owner=self.owner,
            takeover=self.takeover,
            confirmed_completion_events=self.completion_events[-8:],
            max_episode_steps=int(self.task.step_lim),
            remaining_steps=int(self.task.step_lim - self.task.take_action_cnt),
            control_phase="GPT_DIRECT_RECOVERY"
            if self.owner == "gpt"
            else "EVENT_DRIVEN_SYSTEM0",
            allowed_decisions=(
                ["eef", "return_initial_joints", "complete_subtask", "stop"]
                if self.full_goal_ownership
                else [
                    "eef",
                    "return_initial_joints",
                    "resume_system0",
                    "complete_subtask",
                    "stop",
                ]
            )
            if self.owner == "gpt"
            else ["keep_system0", "takeover", "repair_semantics", "stop"],
        )
        if self.direct_grasp:
            packet["protocol"] = (
                "three-events/full-subtask-exclusive-direct-no-proposal.v1"
            )
            packet["eef_execution_limit"] = packet["remaining_steps"]
            packet["direct_control_contract"] = dict(
                unexecuted_system0_proposal_provided=False,
                executed_same_episode_history_retained=self.deliver_system0_history,
                execution_steps="model-selected within remaining native horizon",
                grasp_event="original whole-chunk new-closure review",
            )
        if self._initial_arm_qpos is not None:
            current_qpos = self.native.controller.entity.get_qpos().astype(float)
            errors = {
                arm: float(
                    np.max(
                        np.abs(
                            current_qpos[self.native.controller.ids[arm]]
                            - self._initial_arm_qpos[arm]
                        )
                    )
                )
                for arm in ("left", "right")
            }
            packet["initial_joint_handoff"] = dict(
                source="episode-start measured robot proprioception",
                object_ground_truth_used=False,
                target_arm_qpos={
                    arm: value.tolist()
                    for (arm, value) in self._initial_arm_qpos.items()
                },
                current_joint_error_max_rad=errors,
                exact_return_verified=bool(max(errors.values()) <= 0.003),
                last_return_status=self._initial_joint_return_status,
                rule="Use only after completed-stage objects are released and both arms have visibly cleared them. A failed return keeps GPT ownership.",
            )
        if self.deliver_system0_history:
            packet.update(
                same_episode_system0_experience=experience,
                combined_policy_history=dict(
                    schema="system0_gpt.combined_policy_history.v1",
                    ordering="strict execution order",
                    selection="none",
                    persistent_thread=True,
                    current_observation_last=True,
                    current_system0_delta=experience["delta_transition_ids"],
                    system0_manifest_path=str(self._system0_experience_manifest),
                    system0_transitions_total=len(self._system0_experience),
                    system0_transitions_delivered_after_this_packet=len(
                        self._system0_experience
                    ),
                    gpt_history_path=str(self.output / "history.json"),
                    object_ground_truth_used=False,
                    reward_used=False,
                    outcome_labels_used=False,
                    contract="current three RGB plus complete cumulative same-episode System0 and GPT observation/action/ACK history",
                ),
            )
        if self.index_system0_history:
            packet["same_episode_system0_experience_index"] = (
                self._system0_index_packet()
            )
        packet["recovery"] = dict(
            active=self.owner == "gpt",
            locked_subtask=self.takeover,
            handoff_rule="Entire locked subtask must be confirmed complete; no SYSTEM0 actions during takeover"
            if self.full_goal_ownership
            else "GPT may hand the unchanged in-progress subtask back only after actual RGB/ACK shows a safe state from which a fresh System0 plan can continue; full completion uses complete_subtask instead. No SYSTEM0 actions execute during takeover.",
        )
        if not self.full_goal_ownership:
            packet["direct_control_feedback"] = dict(
                source="GPT targets plus measured robot EEF/gripper ACK only",
                object_ground_truth_used=False,
                reward_used=False,
                latest_motion=self._direct_motion_feedback,
                gripper_command=self._direct_gripper_command_feedback,
                pending_gripper_settle=self._direct_gripper_settle,
                minimum_stationary_gripper_command_steps=self._direct_gripper_min_stationary_steps,
                gripper_feedback_contract="command state/age only; never measured finger gap, contact, grasp or release proof",
                unresolved_lateral_target_shortfall=self._direct_lateral_shortfall,
                open_gripper_release_clearance=self._direct_release_clearance,
                required_release_clearance_m=self._direct_clearance_required_m,
            )
        if packet.get("last_segment"):
            packet["last_segment"] = self._history_segment(packet["last_segment"])
            packet["last_segment"].pop("steps", None)
        self.packet = packet
        self._rewrite_packet(packet)
        if self.deliver_system0_history:
            self._system0_history_delivered = len(self._system0_experience)
        return packet

    @staticmethod
    def _history_observation(packet):
        result = EventDrivenSession._history_observation(packet)
        result["same_episode_system0_experience"] = packet.get(
            "same_episode_system0_experience"
        )
        result["same_episode_system0_experience_index"] = packet.get(
            "same_episode_system0_experience_index"
        )
        result["combined_policy_history"] = packet.get("combined_policy_history")
        return result

    def _new_closure_events(self):
        actions = list(self.model.pending_actions)
        previous = list(self._grippers())
        events = []
        closed_threshold = 0.5
        for offset, action in enumerate(actions):
            values = [float(action[6]), float(action[13])]
            for index, arm in enumerate(("left", "right")):
                if (
                    previous[index] >= closed_threshold
                    and values[index] < closed_threshold
                ):
                    key = (self._chunk_serial, arm, int(self.model.step_count) + offset)
                    if key not in self._approved_closures:
                        events.append(
                            dict(
                                arm=arm,
                                action_offset=offset,
                                closure_attempt_id=f"c{key[0]}_{key[1]}_{key[2]}",
                                command_before=previous[index],
                                command_after=values[index],
                                key=list(key),
                            )
                        )
            previous = values
        return events

    def _operation_event(self):
        if self.owner != "system0":
            return None
        closures = self._new_closure_events()
        if not closures:
            return None
        return dict(
            type="PRE_GRASP_REVIEW",
            layer="ACTION",
            blocking=True,
            evidence=dict(
                scan_scope="entire_valid_chunk",
                closures=closures,
                current_grippers=list(self._grippers()),
                actual_closure_not_yet_executed=True,
            ),
        )

    def _condition_event_update(self, old_condition, new_condition):
        del old_condition, new_condition
        return self._submission_event()

    def _progress_event(self):
        rows = self.model._episode_progress_records
        stride = getattr(self.model, "progress_stride", 1)
        # Windows are source-frame intervals, populated only by real numeric
        # observations. Continuity below makes these slices equivalent to
        # selecting timestamps in [source - window + 1, source].
        median_samples = 8 // stride
        short_samples = 32 // stride
        long_samples = 64 // stride
        edge_samples = 16 // stride
        fresh = rows[self._progress_consumed :]
        self._progress_consumed = len(rows)
        identity = (
            self.semantic_version,
            self._condition_summary()["committed_idx"],
            self._condition_summary()["current_subtask"],
        )
        event = None
        for row in fresh:
            if (int(row["committed_idx"]), row["current_subtask"]) != identity[1:]:
                continue
            source = int(row["env_step"])
            if identity != self._trend_identity or (
                self._trend_source is not None and source != self._trend_source + stride
            ):
                (self._trend_raw, self._trend_smooth) = ([], [])
                (self._trend_streaks, self._trend_latched) = ({}, set())
                self._trend_last_reviewed_chunk = {}
                self._trend_review_evidence = {}
                if identity != self._trend_identity:
                    self._trend_start = source
                self._trend_identity = identity
            self._trend_source = source
            self._trend_raw.append(float(row["local_progress"]))
            from .progress_reference import drawdown as reviewed_drawdown

            reviewed_decline = reviewed_drawdown(self, row, None)
            # Do not credit an unsampled interval before the first observation.
            if (len(self._trend_raw) - 1) * stride < 7:
                continue
            m = float(np.median(self._trend_raw[-median_samples:]))
            self._trend_smooth.append(m)
            smooth = self._trend_smooth
            smooth_span = (len(smooth) - 1) * stride + 1
            age = source - self._trend_start
            drawdown = max(smooth[-(long_samples + 1) :]) - m
            if reviewed_decline is not None:
                drawdown = reviewed_decline
            deltas = np.diff(smooth[-short_samples:]) / stride
            signs = np.sign(deltas[np.abs(deltas) >= 0.02])
            reversals = int(np.sum(signs[1:] != signs[:-1]))
            oscillation = bool(
                smooth_span >= 32
                and np.ptp(smooth[-short_samples:]) >= 0.25
                and (reversals >= 3)
            )
            window = smooth[-long_samples:]
            progress_span = float(np.ptp(window))
            progress_gain = float(
                np.median(window[-edge_samples:]) - np.median(window[:edge_samples])
            )
            stagnation = bool(
                age >= 96
                and smooth_span >= 64
                and 0.05 < float(np.median(window)) < 0.95
                and progress_span <= 0.08
                and progress_gain <= 0.01
            )
            flags = {
                "PROGRESS_DECLINE": drawdown >= 0.1,
                "STARTUP_LOW": age >= 96
                and smooth_span >= 32
                and (max(smooth[-short_samples:]) <= 0.05),
                "HIGH_NO_TRANSITION": age >= 64
                and smooth_span >= 32
                and (min(smooth[-short_samples:]) >= 0.95),
                "PROGRESS_OSCILLATION": oscillation,
                "PROGRESS_STAGNATION": stagnation,
            }
            for name, flag in flags.items():
                previous_streak = self._trend_streaks.get(name, 0)
                self._trend_streaks[name] = (
                    (previous_streak + stride if previous_streak else 1) if flag else 0
                )
                if not flag:
                    self._trend_latched.discard(name)
                    self._trend_last_reviewed_chunk.pop(name, None)
                    getattr(self, "_trend_review_evidence", {}).pop(name, None)
                needed = (
                    8
                    if name
                    in {
                        "PROGRESS_DECLINE",
                        "PROGRESS_OSCILLATION",
                        "PROGRESS_STAGNATION",
                    }
                    else 1
                )
                first_review = name not in self._trend_latched
                if not hasattr(self, "_trend_review_evidence"):
                    self._trend_review_evidence = {}
                previous = self._trend_review_evidence.get(name)
                worsening = previous is not None and (
                    (
                        name == "PROGRESS_DECLINE"
                        and drawdown >= previous["drawdown"] + 0.05
                    )
                    or (
                        name == "PROGRESS_OSCILLATION"
                        and progress_span >= previous["span"] + 0.10
                    )
                    or (
                        name == "PROGRESS_STAGNATION"
                        and m <= previous["progress"] - 0.05
                    )
                )
                # New chunk identity alone is not new failure evidence. Continuing
                # physical execution with the same anomaly eventually is: retain
                # a recheck after three 32-ACK plans, never a wall-clock timer.
                persistent_execution = (
                    previous is not None and source - previous["source"] >= 96
                )
                if (
                    flag
                    and self._trend_streaks[name] >= needed
                    and (first_review or worsening or persistent_execution)
                ):
                    from .progress_coalescing import coalesce

                    if coalesce(self, name, source, m, drawdown, progress_span):
                        # Keep the alarm unlatched for the selected endpoint.
                        # Independent semantic/contact events are still scanned.
                        continue
                    previous_chunk = self._trend_last_reviewed_chunk.get(name)
                    self._trend_latched.add(name)
                    self._trend_last_reviewed_chunk[name] = self._chunk_serial
                    self._trend_review_evidence[name] = dict(
                        source=source, drawdown=drawdown, span=progress_span, progress=m
                    )
                    event = dict(
                        type=name + "_REVIEW",
                        layer="SUBTASK",
                        blocking=True,
                        evidence=dict(
                            source_obs_id=source,
                            stage_age=age,
                            smooth_progress=m,
                            drawdown=drawdown,
                            reversals=reversals,
                            progress_window_ack_count=min(64, smooth_span),
                            progress_window_sample_count=len(window),
                            progress_span=progress_span,
                            progress_gain=progress_gain,
                            persistent_recheck=not first_review,
                            recheck_reason="first"
                            if first_review
                            else "worsened"
                            if worsening
                            else "continued_execution_without_resolution",
                            system0_chunk_serial=self._chunk_serial,
                            previous_reviewed_system0_chunk=previous_chunk,
                        ),
                    )
        return event

    def _fresh_pre_action_event(self):
        if self.owner != "system0":
            raise ValueError("SYSTEM0 execution prohibited while GPT owns the subtask")
        if not self.model.pending_actions:
            self._prepare_fresh_system0_proposal()
        submission = self._submission_event()
        progress = self._progress_event()
        grasp = self._operation_event()
        events = [e for e in (submission, grasp, progress) if e]
        if not events:
            return None
        event = deepcopy(events[0])
        event["combined_trigger_reasons"] = [e["type"] for e in events]
        independent = [deepcopy(e) for e in events[1:] if e is not grasp]
        if independent:
            event["additional_events"] = independent
        if grasp:
            event["closure_evidence"] = grasp["evidence"]
        return event

    def run_until_event(self, *, request_id, reason):
        if self.owner != "system0":
            raise ValueError("Current subtask is owned by GPT direct")
        self._record_review(
            request_id=request_id, decision="keep_system0", reason=reason
        )
        from .progress_reference import acknowledge

        reviewed_reference = acknowledge(self)
        if reviewed_reference is not None:
            self.reviews[-1]["decline_reference"] = reviewed_reference
            write_json(self.output / "reviews.json", self.reviews)
        prior = dict(self.current_event or {})
        closure_evidence = prior.get("closure_evidence") or prior.get("evidence", {})
        for closure in closure_evidence.get("closures", []):
            self._approved_closures.add(tuple(closure["key"]))
        return self._run_system0_interval(reason=reason, prior=prior)

    def _run_system0_interval(self, *, reason, prior):
        """Execute a host-authorized interval; the caller has recorded its decision."""
        if self.owner != "system0":
            raise ValueError("SYSTEM0 interval requires its current control ownership")
        start = int(self.task.take_action_cnt)
        segment = dict(
            segment=len(self.segments),
            source="SYSTEM0_POLICY",
            start_step=start,
            requested_steps="until_three_event_boundary",
            reason=reason,
            review_event_before=prior,
            subtask_before=self._condition_summary(),
            steps=[],
        )
        event = None
        while not self._terminal():
            event = self._fresh_pre_action_event()
            if event:
                break
            system0_before = self._system0_observation_snapshot()
            hook = getattr(self, "_before_system0_dispatch", None)
            dispatched = hook() if hook is not None else None
            if dispatched is not None:
                row, candidate_event = dispatched["row"], dispatched["event"]
                if row is None:
                    event = candidate_event
                    break
            else:
                (row, candidate_event) = EventDrivenSession._execute_system0_step(self)
            row.update(
                owner="system0",
                owner_epoch=self.owner_epoch,
                semantic_version=self.semantic_version,
            )
            self._record_system0_step_experience(row, system0_before)
            segment["steps"].append(row)
            if len(segment["steps"]) % 16 == 0:
                self._write_heartbeat()
            if candidate_event:
                if dispatched is not None and not self._terminal():
                    self._prepare_fresh_system0_proposal()
                    independent = self._fresh_pre_action_event()
                    if independent:
                        candidate_event.setdefault("additional_events", []).append(
                            independent
                        )
                event = candidate_event
            if event:
                break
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
            return dict(result=self._finish("native_terminal"), packet=None)
        self._next_event = event
        return dict(result=None, packet=self.publish(event["type"].lower()))

    def _write_heartbeat(self):
        write_json(
            self.output / "heartbeat.json",
            dict(
                updated_unix=time.time(),
                step_id=int(self.task.take_action_cnt),
                owner=self.owner,
                system05=self._condition_summary(),
                takeover=self.takeover,
            ),
        )

    def _append_native_row(self, row):
        row.update(
            owner=self.owner,
            owner_epoch=self.owner_epoch,
            semantic_version=self.semantic_version,
            takeover_id=None if self.takeover is None else self.takeover["takeover_id"],
        )
        super()._append_native_row(row)

    def _check_evidence(self, evidence):
        if (
            not isinstance(evidence, dict)
            or not str(evidence.get("reason", "")).strip()
        ):
            raise ValueError("Explicit visual evidence reason required")
        paths = evidence.get("observation_paths", [])
        if (
            not paths
            or str(
                self.output
                / "observations"
                / f"{self.observation_index - 1:04d}"
                / "observation.json"
            )
            not in paths
        ):
            raise ValueError("Evidence must include the latest actual observation path")
        root = (self.output / "observations").resolve()
        for raw in paths:
            path = Path(raw).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Evidence reference outside this episode")

    @staticmethod
    def _check_satisfied_requirements(requirements, *, context):
        if not isinstance(requirements, list) or not requirements:
            raise ValueError(f"{context} requires a non-empty requirements list")
        for item in requirements:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("description"), str)
                or (not item["description"].strip())
                or (item.get("satisfied") is not True)
            ):
                raise ValueError(
                    f"Every explicit {context} requirement must be an object with a non-empty description and satisfied=true"
                )

    def start_takeover(self, *, request_id, reason, evidence):
        if self.owner != "system0":
            raise ValueError("A direct takeover is already active")
        self._check_evidence(evidence)
        active = self._condition_summary()
        self._record_review(
            request_id=request_id, decision="takeover_current_subtask", reason=reason
        )
        self._discard_system0_suffix()
        self._initial_joint_return_status = None
        self.owner = "gpt"
        self.owner_epoch += 1
        self.takeover = dict(
            takeover_id=uuid.uuid4().hex,
            instance_id=active["instance_id"],
            text=active["current_subtask"],
            committed_idx=active["committed_idx"],
            completion_scope="entire_approved_subtask"
            if self.full_goal_ownership
            else "trajectory_recovery_or_entire_approved_subtask",
            started_step=int(self.task.take_action_cnt),
            start_evidence=evidence,
            completed=False,
            recovered=False,
        )
        self.takeovers.append(self.takeover)
        self.history[-1]["result"] = dict(
            source="OWNERSHIP_TRANSITION",
            executed_steps=0,
            locked_subtask=self.takeover.copy(),
            owner="gpt",
        )
        self._next_event = dict(
            type="GPT_DIRECT_REVIEW",
            layer="ACTION",
            blocking=True,
            evidence={"entire_subtask_locked": True},
        )
        write_json(self.output / "takeovers.json", self.takeovers)
        return dict(result=None, packet=self.publish("direct_takeover_started"))

    def _same_subtask_handoff_condition(self):
        """Resolve current visual progress without changing semantic stage state."""
        self._sync_semantic_source_history()
        self.model._collect_completed_progress()
        return self.model._latest_progress_condition

    def resume_system0(self, *, request_id, reason, evidence):
        """Return a recovered, still in-progress stage to a fresh System0 plan."""
        if self.owner != "gpt" or not self.takeover:
            raise ValueError("No direct recovery takeover is active")
        self._check_evidence(evidence)
        if evidence.get("instance_id") != self.takeover["instance_id"]:
            raise ValueError(
                "Recovery handoff requires the matching active subtask instance"
            )
        if evidence.get("entire_subtask_complete") is True:
            raise ValueError(
                "Use complete_subtask when the entire active stage is complete"
            )
        if (
            evidence.get("trajectory_recovered") is not True
            or evidence.get("safe_system0_entry") is not True
        ):
            raise ValueError(
                "Recovery handoff requires trajectory_recovered and safe_system0_entry evidence"
            )
        requirements = evidence.get("requirements", [])
        self._check_satisfied_requirements(
            requirements, context="same-subtask recovery"
        )
        active_before = self._condition_summary()
        if active_before["instance_id"] != self.takeover["instance_id"]:
            raise ValueError("Active semantic stage changed during direct recovery")
        self._record_review(
            request_id=request_id,
            decision="recover_and_resume_same_subtask",
            reason=reason,
        )
        self._discard_system0_suffix()
        if not self._discarded_prepared_observation:
            self._ingest_before_external_action()
        condition = self._same_subtask_handoff_condition()
        active_after = self._condition_summary()
        if (
            active_after["instance_id"] != self.takeover["instance_id"]
            or active_after["current_subtask"] != self.takeover["text"]
            or active_after["committed_idx"] != self.takeover["committed_idx"]
        ):
            raise RuntimeError(
                "Same-subtask recovery handoff changed System05 stage identity"
            )
        record = dict(self.takeover)
        record.update(
            recovered=True,
            recovered_step=int(self.task.take_action_cnt),
            recovery_evidence=evidence,
            handoff_kind="same_subtask_recovery",
        )
        self.takeover.update(record)
        self.recovery_handoffs.append(dict(record))
        self.history[-1]["result"] = dict(
            source="SAME_SUBTASK_RECOVERY_HANDOFF",
            executed_steps=0,
            recovered_subtask=dict(record),
            semantic_state_unchanged=True,
        )
        self.owner = "system0"
        self.owner_epoch += 1
        self.takeover = None
        self._replan_from_ingested_observation(condition)
        write_json(self.output / "takeovers.json", self.takeovers)
        write_json(self.output / "recovery_handoffs.json", self.recovery_handoffs)
        self._next_event = dict(
            type="SAME_SUBTASK_RECOVERY_HANDOFF",
            layer="ACTION",
            blocking=False,
            evidence={"semantic_state_unchanged": True},
        )
        packet = self.publish("same_subtask_recovery_handoff")
        return self.run_until_event(
            request_id=packet["request_id"],
            reason="System0 resumes from the recovered current observation",
        )

    def run_gpt_eef(self, response):
        if self.owner != "gpt" or not self.takeover:
            raise ValueError("Direct action requires a locked current subtask")
        from event_trigger.policy_agent.robodojo.robodojo_server.gpt_only_client import (
            validate_action,
        )

        validate_action(
            dict(response, mode="eef"),
            dict(self.packet, current_eef=self.packet["current_eef"]),
        )
        before_eef = self._eef_summary()
        before_grippers = list(self._grippers())
        if self.require_verified_preclosure:
            target = response.get("target", {})
            closing_arms = [
                arm
                for (index, arm) in enumerate(("left", "right"))
                if before_grippers[index] >= 0.5
                and bool(target.get(arm, {}).get("gripper_closed", False))
            ]
            if closing_arms:
                previous = self.segments[-1] if self.segments else None
                previous_target = None
                if previous and previous.get("steps"):
                    previous_target = previous["steps"][-1].get("target", {})
                status = (
                    {} if previous is None else previous.get("controller_status") or {}
                )
                valid_open_approach = (
                    previous is not None
                    and previous.get("source") == "GPT_ACTION"
                    and (int(previous.get("executed_steps", 0)) > 0)
                    and (status.get("status") == "executed")
                    and (status.get("tracking_ok") is True)
                    and (status.get("physical_tracking_verified") is True)
                    and (status.get("halt_at_measured_state") is not True)
                    and isinstance(previous_target, dict)
                    and all(
                        (
                            previous_target.get(arm, {}).get("gripper_closed") is False
                            for arm in closing_arms
                        )
                    )
                )
                if not valid_open_approach:
                    arms = ", ".join(closing_arms)
                    raise ValueError(
                        "Verified pre-closure gate rejected the "
                        + arms
                        + " gripper closure. The immediately preceding GPT segment must be a successfully executed, tracking-verified open-gripper approach with no halt. Current execution feedback does not establish that prerequisite."
                    )
        if not self.full_goal_ownership:
            self._validate_direct_control_guard(response, before_eef, before_grippers)
        self._initial_joint_return_status = None
        self._record_review(
            request_id=response["request_id"],
            decision="gpt_direct_eef",
            reason=response["reason"],
        )
        self.history[-1]["response"].update(response)
        self._next_event = dict(
            type="GPT_DIRECT_REVIEW",
            layer="ACTION",
            blocking=True,
            evidence={"entire_subtask_locked": True},
        )
        reply = CombinedSession.run_gpt_eef(
            self, dict(response, intervention_layer="ACTION")
        )
        after_eef = self._eef_summary()
        after_grippers = list(self._grippers())
        executed_steps = int(self.segments[-1].get("executed_steps", 0))
        if not self.full_goal_ownership:
            self._update_direct_control_feedback(
                response=response,
                before_eef=before_eef,
                before_grippers=before_grippers,
                after_eef=after_eef,
                after_grippers=after_grippers,
                executed_steps=executed_steps,
            )
        for row in self.segments[-1]["steps"]:
            row.update(
                owner="gpt",
                owner_epoch=self.owner_epoch,
                takeover_id=self.takeover["takeover_id"],
            )
        if reply.get("packet") is not None and (not self.full_goal_ownership):
            feedback = dict(
                source="GPT targets plus measured robot EEF/gripper ACK only",
                object_ground_truth_used=False,
                reward_used=False,
                latest_motion=self._direct_motion_feedback,
                gripper_command=self._direct_gripper_command_feedback,
                pending_gripper_settle=self._direct_gripper_settle,
                minimum_stationary_gripper_command_steps=self._direct_gripper_min_stationary_steps,
                gripper_feedback_contract="command state/age only; never measured finger gap, contact, grasp or release proof",
                unresolved_lateral_target_shortfall=self._direct_lateral_shortfall,
                open_gripper_release_clearance=self._direct_release_clearance,
                required_release_clearance_m=self._direct_clearance_required_m,
            )
            reply["packet"]["direct_control_feedback"] = feedback
            self.packet = reply["packet"]
            self._rewrite_packet(self.packet)
        self._write_heartbeat()
        return reply

    def return_initial_joints(self, *, request_id, reason, evidence):
        """Restore both arm joints to their measured episode-start values."""
        if self.owner != "gpt" or not self.takeover:
            raise ValueError("Initial-joint return requires a locked GPT subtask")
        if self._initial_arm_qpos is None:
            raise ValueError("Episode-start joint pose is unavailable")
        self._check_evidence(evidence)
        if evidence.get("entire_subtask_complete") is not True:
            raise ValueError(
                "Initial-joint return requires entire_subtask_complete=true"
            )
        self._check_satisfied_requirements(
            evidence.get("requirements"), context="initial-joint return"
        )
        if any((float(value) < 0.5 for value in self._grippers())):
            raise ValueError(
                "Both grippers must be released and commanded open before joint return"
            )
        self._record_review(
            request_id=request_id, decision="return_initial_joints", reason=reason
        )
        self.history[-1]["response"].update(
            dict(
                mode="return_initial_joints",
                request_id=request_id,
                reason=reason,
                evidence=evidence,
            )
        )
        discarded = self._discard_system0_suffix()
        start = int(self.task.take_action_cnt)
        segment = dict(
            segment=len(self.segments),
            source="GPT_RETURN_INITIAL_JOINTS",
            start_step=start,
            requested_steps="bounded_exact_episode_start_joint_return",
            reason=reason,
            discarded_system0_suffix=discarded,
            subtask_before=self._condition_summary(),
            steps=[],
        )
        last_status = None
        tolerance = 0.003
        for iteration in range(64):
            if self._terminal():
                break
            current = self.native.controller.entity.get_qpos().astype(float)
            errors = {
                arm: self._initial_arm_qpos[arm]
                - current[self.native.controller.ids[arm]]
                for arm in ("left", "right")
            }
            if (
                max((float(np.max(np.abs(value))) for value in errors.values()))
                <= tolerance
            ):
                break
            if not (iteration == 0 and self._discarded_prepared_observation):
                self._ingest_before_external_action()
            before_physics = int(self.task.scene.physics_steps)
            before_native = int(self.task.take_action_cnt)
            started = time.monotonic()
            action = None
            for retry_scale in (1.0, 0.5, 0.25, 0.125):
                step_limit = 0.045 * retry_scale
                candidate = []
                for arm in ("left", "right"):
                    measured = current[self.native.controller.ids[arm]]
                    arm_error = float(np.max(np.abs(errors[arm])))
                    if arm_error <= tolerance:
                        target = measured.copy()
                    else:
                        target = measured + np.clip(
                            errors[arm], -step_limit, step_limit
                        )
                    if tolerance < arm_error <= step_limit:
                        target = self._initial_arm_qpos[arm].copy()
                    candidate.extend([*target.tolist(), 1.0])
                action = candidate
                last_status = self.native.controller.execute(self.task, action)
                if last_status.get("executed", False):
                    break
                if last_status.get("status") != "planning_failed":
                    break
            if not last_status.get("executed", False):
                break
            if self.task.take_action_cnt != before_native + 1:
                raise RuntimeError(
                    "Initial-joint return did not produce one native ACK"
                )
            self.model.step_count += 1
            self._discarded_prepared_observation = False
            self.native.last_obs = self.native.observation()
            self.native.video.append_data(self.native.mosaic(self.native.last_obs))
            after = self.native.controller.entity.get_qpos().astype(float)
            row = dict(
                step_id=int(self.task.take_action_cnt),
                source="GPT_RETURN_INITIAL_JOINTS",
                action=[float(value) for value in action],
                target=dict(kind="episode_start_arm_qpos", grippers="open"),
                controller_status=last_status,
                joint_error_max_rad={
                    arm: float(
                        np.max(
                            np.abs(
                                after[self.native.controller.ids[arm]]
                                - self._initial_arm_qpos[arm]
                            )
                        )
                    )
                    for arm in ("left", "right")
                },
                subtask=self._condition_summary(),
                physics_substeps=int(self.task.scene.physics_steps) - before_physics,
                wall_seconds=time.monotonic() - started,
                native_success=bool(self.task.eval_success),
            )
            segment["steps"].append(row)
            self._append_native_row(row)
            if not last_status.get("tracking_ok", False):
                break
        final_qpos = self.native.controller.entity.get_qpos().astype(float)
        final_errors = {
            arm: float(
                np.max(
                    np.abs(
                        final_qpos[self.native.controller.ids[arm]]
                        - self._initial_arm_qpos[arm]
                    )
                )
            )
            for arm in ("left", "right")
        }
        verified = bool(max(final_errors.values()) <= tolerance)
        self._initial_joint_return_status = dict(
            attempted=True,
            verified=verified,
            tolerance_rad=tolerance,
            final_joint_error_max_rad=final_errors,
            controller_status=last_status,
            completed_step=int(self.task.take_action_cnt),
        )
        segment.update(
            end_step=int(self.task.take_action_cnt),
            executed_steps=int(self.task.take_action_cnt) - start,
            subtask_after=self._condition_summary(),
            controller_status=last_status,
            exact_return_verified=verified,
            final_joint_error_max_rad=final_errors,
            terminal=self._terminal(),
        )
        self.segments.append(segment)
        write_json(self.output / "segments.json", self.segments)
        self._write_heartbeat()
        if self._terminal():
            return dict(result=self._finish("native_terminal"), packet=None)
        self._next_event = dict(
            type="POST_INITIAL_JOINT_RETURN_REVIEW",
            layer="ACTION",
            blocking=True,
            evidence=dict(
                exact_return_verified=verified, final_joint_error_max_rad=final_errors
            ),
        )
        return dict(
            result=None, packet=self.publish("post_initial_joint_return_review")
        )

    def _validate_direct_control_guard(self, response, current_eef, current_grippers):
        """Reject two robot-motion hazards visible from the direct ACK history.

        A gripper-command transition must begin with the active EEF stationary
        for a full five-ACK call, and arm motion remains blocked until a short
        stationary settle window has elapsed.  This accounts for actuator
        motion without treating commanded state as measured finger geometry.
        A release cannot follow an unresolved lateral target shortfall: the
        intended alignment never became measured robot motion.  After opening,
        an arm must achieve measured vertical clearance before its first
        substantial lateral transit.  Both checks are embodiment-generic and
        deliberately know nothing about objects or task success.
        """
        for index, arm in enumerate(("left", "right")):
            target = response["target"][arm]
            target_closed = bool(target["gripper_closed"])
            current_closed = float(current_grippers[index]) < 0.5
            current = np.asarray(current_eef[arm]["position"], dtype=np.float64)
            goal = np.asarray(target["position"], dtype=np.float64)
            position_distance = float(np.linalg.norm(goal - current))
            angle = self._target_orientation_distance(current_eef[arm], target)
            stationary = bool(
                position_distance <= self._direct_gripper_stationary_position_m
                and angle <= self._direct_gripper_stationary_angle_rad
            )
            if (
                current_closed
                and (not target_closed)
                and (arm in self._direct_lateral_shortfall)
            ):
                item = self._direct_lateral_shortfall[arm]
                raise ValueError(
                    f"Release blocked for {arm}: the previous lateral alignment target was not reached by measured EEF (remaining_xy_error_m={item['remaining_xy_error_m']:.4f}). Use the current RGB and measured EEF to obtain a reachable closed-gripper alignment, then reassess before opening."
                )
            if target_closed != current_closed:
                if int(response.get("steps", 0)) != 5 or not stationary:
                    raise ValueError(
                        f"Gripper transition blocked for {arm}: this control profile requires a stationary measured EEF pose for exactly 5 ACK steps. Commanded state is not measured finger gap; inspect fresh RGB and actual actuator feedback before the next motion."
                    )
            pending = self._direct_gripper_settle.get(arm)
            if (
                pending is not None
                and target_closed == current_closed
                and (not stationary)
                and (
                    int(pending["stationary_steps"])
                    < self._direct_gripper_min_stationary_steps
                )
            ):
                raise ValueError(
                    f"Arm motion blocked for {arm}: only {pending['stationary_steps']} stationary ACK steps have followed the gripper command transition; at least {self._direct_gripper_min_stationary_steps} are required. Hold the current measured EEF pose with the same gripper command in 5-step batches, inspect fresh RGB for physical finger settling, then reassess."
                )
            anchor = self._direct_release_clearance.get(arm)
            if target_closed or anchor is None:
                continue
            clearance = float(current[2] - anchor["release_z_m"])
            if clearance >= self._direct_clearance_required_m:
                self._direct_release_clearance.pop(arm, None)
                continue
            lateral = float(np.linalg.norm(goal[:2] - current[:2]))
            if lateral > 0.005:
                raise ValueError(
                    f"Open-gripper lateral transit blocked for {arm}: measured clearance since release is {clearance:.4f} m, below this control profile's required {self._direct_clearance_required_m:.4f} m."
                )

    @staticmethod
    def _target_orientation_distance(current, target):
        if "quaternion_wxyz" not in current or "quaternion_wxyz" not in target:
            return 0.0
        q0 = np.asarray(current["quaternion_wxyz"], dtype=np.float64)
        q1 = np.asarray(target["quaternion_wxyz"], dtype=np.float64)
        q0 /= max(np.linalg.norm(q0), 1e-12)
        q1 /= max(np.linalg.norm(q1), 1e-12)
        return 2.0 * math.acos(float(np.clip(abs(np.dot(q0, q1)), -1.0, 1.0)))

    def _update_direct_control_feedback(
        self,
        *,
        response,
        before_eef,
        before_grippers,
        after_eef,
        after_grippers,
        executed_steps,
    ):
        for index, arm in enumerate(("left", "right")):
            p0 = np.asarray(before_eef[arm]["position"], dtype=np.float64)
            p1 = np.asarray(after_eef[arm]["position"], dtype=np.float64)
            goal = np.asarray(response["target"][arm]["position"], dtype=np.float64)
            command = goal - p0
            actual = p1 - p0
            remaining = goal - p1
            command_xy = command[:2]
            requested_xy = float(np.linalg.norm(command_xy))
            if requested_xy > 1e-09:
                projected_fraction = float(
                    np.dot(actual[:2], command_xy) / np.dot(command_xy, command_xy)
                )
            else:
                projected_fraction = 1.0
            remaining_xy = float(np.linalg.norm(remaining[:2]))
            lateral_shortfall = bool(
                executed_steps > 0
                and requested_xy >= 0.01
                and (projected_fraction < 0.35 or remaining_xy > 0.012)
            )
            item = dict(
                executed_steps=int(executed_steps),
                requested_position_delta_m=command.tolist(),
                measured_position_delta_m=actual.tolist(),
                remaining_position_error_m=remaining.tolist(),
                requested_xy_distance_m=requested_xy,
                measured_xy_projected_fraction=projected_fraction,
                remaining_xy_error_m=remaining_xy,
                lateral_target_shortfall=lateral_shortfall,
            )
            self._direct_motion_feedback[arm] = item
            if lateral_shortfall:
                self._direct_lateral_shortfall[arm] = dict(
                    at_step=int(self.task.take_action_cnt),
                    requested_xy_m=goal[:2].tolist(),
                    remaining_xy_error_m=remaining_xy,
                    measured_xy_projected_fraction=projected_fraction,
                )
            elif requested_xy >= 0.01 and executed_steps > 0:
                self._direct_lateral_shortfall.pop(arm, None)
            before_closed = float(before_grippers[index]) < 0.5
            after_closed = float(after_grippers[index]) < 0.5
            target_closed = bool(response["target"][arm]["gripper_closed"])
            requested_angle = self._target_orientation_distance(
                before_eef[arm], response["target"][arm]
            )
            stationary = bool(
                float(np.linalg.norm(command))
                <= self._direct_gripper_stationary_position_m
                and requested_angle <= self._direct_gripper_stationary_angle_rad
            )
            transition = target_closed != before_closed
            previous_feedback = self._direct_gripper_command_feedback.get(arm)
            same_tracked_command = bool(
                previous_feedback is not None
                and bool(previous_feedback["gripper_closed_command"]) == target_closed
                and (not transition)
            )
            command_age = (
                int(previous_feedback["command_age_steps"])
                if same_tracked_command
                else 0
            ) + int(executed_steps)
            if transition:
                stationary_steps = int(executed_steps) if stationary else 0
                self._direct_gripper_settle[arm] = dict(
                    gripper_closed_command=target_closed,
                    transition_step=int(self.task.take_action_cnt)
                    - int(executed_steps),
                    stationary_steps=stationary_steps,
                    required_stationary_steps=self._direct_gripper_min_stationary_steps,
                )
            else:
                pending = self._direct_gripper_settle.get(arm)
                if (
                    pending is not None
                    and bool(pending["gripper_closed_command"]) == target_closed
                ):
                    if stationary:
                        pending["stationary_steps"] = int(
                            pending["stationary_steps"]
                        ) + int(executed_steps)
                    else:
                        pending["stationary_steps"] = 0
                    if (
                        int(pending["stationary_steps"])
                        >= self._direct_gripper_min_stationary_steps
                    ):
                        self._direct_gripper_settle.pop(arm, None)
            pending = self._direct_gripper_settle.get(arm)
            self._direct_gripper_command_feedback[arm] = dict(
                gripper_closed_command=target_closed,
                command_age_steps=command_age,
                stationary_command_steps=int(pending["stationary_steps"])
                if pending is not None
                else None,
                minimum_stationary_steps=self._direct_gripper_min_stationary_steps,
                physically_settled_unknown=True,
                measured_finger_gap_available=False,
                contact_or_grasp_proof=False,
            )
            if before_closed and (not after_closed) and (executed_steps > 0):
                self._direct_release_clearance[arm] = dict(
                    release_step=int(self.task.take_action_cnt),
                    release_z_m=float(p1[2]),
                )
            if after_closed:
                self._direct_release_clearance.pop(arm, None)
            else:
                anchor = self._direct_release_clearance.get(arm)
                if (
                    anchor is not None
                    and float(p1[2] - anchor["release_z_m"])
                    >= self._direct_clearance_required_m
                ):
                    self._direct_release_clearance.pop(arm, None)

    def _apply_semantic_state(self, *, next_text, completed, advance):
        active = self._condition_summary()
        self._sync_semantic_source_history()
        self.model._progress_futures.clear()
        self.model._progress_gate_limits.clear()
        condition = self.model.conditioner.repair_semantic_state(
            instruction=str(self.task.get_instruction()),
            source_task_name=self.task_name,
            patch=dict(
                expected_subtask=active["current_subtask"],
                expected_committed_idx=active["committed_idx"],
                approved_current_subtask=next_text,
                approved_completed_subtasks=completed,
                advance=advance,
                memory_version=getattr(self, "memory_version", None),
            ),
        )
        if (
            condition.current_subtask != next_text
            or list(condition.execution_history) != completed
            or condition.planner_committed_idx != active["committed_idx"] + int(advance)
        ):
            from event_trigger.policy_agent.robodojo.io import ControllerContractError

            raise ControllerContractError(
                "Semantic provider did not commit the approved goal and completed memory"
            )
        self.model._latest_progress_condition = condition
        self.model._latched_progress_condition = None
        self.model._latched_progress_env_step = None
        self.model._latched_progress_from_idx = None
        self.model._deferred_progress_committed_idx = None
        self._announced_transition_ids.clear()
        self.semantic_version += 1
        self._progress_consumed = len(self.model._episode_progress_records)
        self._trend_identity = None
        return condition

    def repair_semantics(
        self, *, request_id, reason, evidence, next_text, completed, advance
    ):
        if self.owner != "system0":
            raise ValueError(
                "During takeover only full completion permits a stage change"
            )
        self._check_evidence(evidence)
        if advance and evidence.get("entire_subtask_complete") is not True:
            from .press_policy_trust import authorizes_commit

            if not authorizes_commit(self, request_id, evidence, next_text, completed):
                raise ValueError(
                    "Advance requires complete current subtask evidence or a bound policy-trust transaction"
                )
        self._record_review(
            request_id=request_id, decision="semantic_repair_no_takeover", reason=reason
        )
        self._discard_system0_suffix()
        prepared = self._discarded_prepared_observation
        if not prepared:
            self._ingest_before_external_action()
        condition = self._apply_semantic_state(
            next_text=next_text, completed=completed, advance=advance
        )
        if advance:
            from .stage_journal import record

            record(self, condition, evidence)
        self.owner_epoch += 1
        self._replan_from_ingested_observation(condition)
        record = dict(
            at_step=int(self.task.take_action_cnt),
            evidence=evidence,
            next_text=next_text,
            completed_subtasks=completed,
            advance=advance,
        )
        self.semantic_patches.append(record)
        self.history[-1]["result"] = dict(
            source="SEMANTIC_COMMIT", executed_steps=0, patch=record
        )
        write_json(self.output / "semantic_patches.json", self.semantic_patches)
        self._next_event = dict(
            type="SEMANTIC_COMMIT_HANDOFF", layer="SUBTASK", blocking=False, evidence={}
        )
        packet = self.publish("semantic_commit_handoff")
        return self.run_until_event(
            request_id=packet["request_id"],
            reason="Resume after evidenced semantic commit",
        )

    def complete_subtask(self, *, request_id, reason, evidence, next_text, completed):
        if self.owner != "gpt" or not self.takeover:
            raise ValueError("No locked direct takeover to complete")
        self._check_evidence(evidence)
        if (
            evidence.get("entire_subtask_complete") is not True
            or evidence.get("instance_id") != self.takeover["instance_id"]
        ):
            raise ValueError(
                "Full locked subtask completion with matching instance required"
            )
        requirements = evidence.get("requirements", [])
        self._check_satisfied_requirements(requirements, context="full-subtask")
        if self.require_initial_joint_return:
            status = self._initial_joint_return_status or {}
            if status.get("verified") is not True:
                raise ValueError(
                    "Full-subtask handoff requires a verified exact return to the episode-start arm joint pose"
                )
        self._record_review(
            request_id=request_id,
            decision="complete_subtask_and_handoff",
            reason=reason,
        )
        if not self._discarded_prepared_observation:
            self._ingest_before_external_action()
        condition = self._apply_semantic_state(
            next_text=next_text, completed=completed, advance=True
        )
        from .stage_journal import record

        record(self, condition, evidence)
        self.takeover.update(
            completed=True,
            completed_step=int(self.task.take_action_cnt),
            completion_evidence=evidence,
        )
        self.completion_events.append(dict(self.takeover))
        self.history[-1]["result"] = dict(
            source="COMPLETION_HANDOFF",
            executed_steps=0,
            complete_subtask=dict(self.takeover),
        )
        self.owner = "system0"
        self.owner_epoch += 1
        self.takeover = None
        self._replan_from_ingested_observation(condition)
        write_json(self.output / "takeovers.json", self.takeovers)
        write_json(self.output / "completion_events.json", self.completion_events)
        self._next_event = dict(
            type="COMPLETION_HANDOFF", layer="SUBTASK", blocking=False, evidence={}
        )
        packet = self.publish("complete_subtask_handoff")
        return self.run_until_event(
            request_id=packet["request_id"],
            reason="System0 resumes after full subtask completion",
        )

    def _finish(self, reason, *, early_stop=False):
        result = EventDrivenSession._finish(self, reason, early_stop=early_stop)
        result.update(
            schema="event_supervisor.result.v1",
            takeover_count=len(self.takeovers),
            completed_takeovers=sum(
                (t.get("completed", False) for t in self.takeovers)
            ),
            recovered_takeovers=sum(
                (t.get("recovered", False) for t in self.takeovers)
            ),
            same_subtask_recovery_handoffs=len(self.recovery_handoffs),
            completion_events=len(self.completion_events),
            owner_at_end=self.owner,
            unresolved_takeover=self.takeover,
            recovery_completed_before_handoff=self.takeover is None,
            no_system0_execution_during_takeover=True,
        )
        write_json(self.output / "result.json", result)
        write_json(self.output / "takeovers.json", self.takeovers)
        write_json(self.output / "recovery_handoffs.json", self.recovery_handoffs)
        write_json(self.output / "completion_events.json", self.completion_events)
        return result
