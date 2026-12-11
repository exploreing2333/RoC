import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from event_trigger.engine.combined_session import write_json
from event_trigger.engine.contact_events import EventGatedContactSession


class ActionReviewDirectSession(EventGatedContactSession):
    def __init__(self, *args, **kwargs):
        self._action_review_snapshot = None
        self._active_action_review = None
        self.action_reviews = []
        super().__init__(*args, **kwargs)

    def _planned_pose(self, arm, joints):
        transform = (
            self.native.root_transform
            @ self.native.fks[arm].matrix(joints)
            @ self.native.offsets[arm]
        )
        quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat()
        return dict(
            position=transform[:3, 3].tolist(),
            quaternion_wxyz=quaternion[[3, 0, 1, 2]].tolist(),
            nominal_gripper_center=(
                transform[:3, 3] + 0.12 * transform[:3, 0]
            ).tolist(),
            jaw_closing_axis_world=transform[:3, 1].tolist(),
        )

    def _system0_proposal_summary(self, directory):
        self._action_review_snapshot = None
        if self.owner != "system0" or not self.model.pending_actions:
            return None
        count = self._system0_prefix_max_steps(
            int(self.task.step_lim - self.task.take_action_cnt)
        )
        actions = [
            np.asarray(a).copy() for a in list(self.model.pending_actions)[:count]
        ]
        if not actions or any(
            (a.shape != (14,) or not np.isfinite(a).all() for a in actions)
        ):
            raise RuntimeError(
                "A SYSTEM0 action review requires finite fourteen-component commands"
            )
        policy_state = self._system0_policy_state_summary()
        before_q = np.asarray(policy_state["measured_state"], dtype=float)
        measured = self._eef_summary()
        trajectory = []
        for offset, action in enumerate(actions):
            point = dict(queue_index=offset, action_qpos=action.tolist())
            for arm, start in (("left", 0), ("right", 7)):
                target = self._planned_pose(arm, action[start : start + 6])
                previous = measured[arm] if offset == 0 else trajectory[-1][arm]
                target.update(
                    delta_position_from_current_m=(
                        np.asarray(target["position"]) - measured[arm]["position"]
                    ).tolist(),
                    delta_position_from_previous_m=(
                        np.asarray(target["position"]) - previous["position"]
                    ).tolist(),
                    joint_interpolation_midpoint=self._planned_pose(
                        arm,
                        0.5 * (before_q[start : start + 6] + action[start : start + 6]),
                    ),
                    gripper_opening_raw=float(action[start + 6]),
                    gripper_opening_command=float(np.clip(action[start + 6], 0.0, 1.0)),
                )
                point[arm] = target
            trajectory.append(point)
            before_q = action.astype(float)
        digest = hashlib.sha256(np.stack(actions).tobytes()).hexdigest()
        goal = self._condition_summary()
        proposal_id = f"system0-c{self._chunk_serial}-s{self.task.take_action_cnt}-v{self.semantic_version}-{digest[:16]}"
        proposal = dict(
            schema="system0.robot_action_review.v1",
            proposal_id=proposal_id,
            source_chunk_serial=self._chunk_serial,
            source_native_step=int(self.task.take_action_cnt),
            semantic_version=self.semantic_version,
            owner_epoch=self.owner_epoch,
            remaining_actions=len(self.model.pending_actions),
            reviewable_actions=len(actions),
            action_format="absolute qpos: left q1..q6/opening, right q1..q6/opening",
            actions_qpos=[a.tolist() for a in actions],
            eef_trajectory=trajectory,
            frame="world",
            link="native_eef",
            injected_condition=goal,
            interpretation="UNEXECUTED robot intent only. FK endpoints and joint midpoints are not predicted physical/object states. Infer effects from current RGB and own episode history.",
            object_ground_truth_used=False,
            future_simulation_used=False,
            action_sha256=digest,
            proposal_path=str(directory / "system0_action_review.json"),
        )
        write_json(directory / "system0_action_review.json", proposal)
        self._action_review_snapshot = dict(proposal=proposal, actions=actions)
        return proposal

    def _validate_action_approval(self, *, request_id, steps, proposal_id, prediction):
        if request_id != self.request_id or self.owner != "system0":
            raise ValueError(
                "Current SYSTEM0-owned request required for action approval"
            )
        snapshot = self._action_review_snapshot
        if snapshot is None or proposal_id != snapshot["proposal"]["proposal_id"]:
            raise ValueError(
                "keep_system0 requires the current robot-action proposal_id"
            )
        proposal = snapshot["proposal"]
        if (
            proposal["source_native_step"] != int(self.task.take_action_cnt)
            or proposal["source_chunk_serial"] != self._chunk_serial
            or proposal["semantic_version"] != self.semantic_version
            or (proposal["owner_epoch"] != self.owner_epoch)
            or any(
                (
                    (proposal["injected_condition"] or {}).get(k)
                    != (self._condition_summary() or {}).get(k)
                    for k in ("current_subtask", "committed_idx", "instance_id")
                )
            )
        ):
            raise ValueError(
                "Robot-action proposal became stale; review the new action/state"
            )
        if type(steps) is not int or not 1 <= steps <= len(snapshot["actions"]):
            raise ValueError("Choose a prefix within the current reviewed candidate")
        required = ("robot_motion", "object_effect", "contact_risk", "goal_effect")
        if not isinstance(prediction, dict) or any(
            (
                not isinstance(prediction.get(k), str) or not prediction[k].strip()
                for k in required
            )
        ):
            raise ValueError(
                "Predict robot_motion, object_effect, contact_risk and goal_effect before keep_system0"
            )
        queued = list(self.model.pending_actions)
        if len(queued) < steps or any(
            (
                not np.array_equal(np.asarray(queued[i]), snapshot["actions"][i])
                for i in range(steps)
            )
        ):
            raise ValueError("Pending SYSTEM0 commands differ from the reviewed prefix")
        return dict(
            proposal_id=proposal_id,
            request_id=request_id,
            start_step=int(self.task.take_action_cnt),
            requested_steps=steps,
            source_chunk_serial=self._chunk_serial,
            prediction=dict(prediction),
            approved_goal=proposal["injected_condition"],
            actions_qpos=[a.tolist() for a in snapshot["actions"][:steps]],
            executed_actions_qpos=[],
            executed_steps=0,
        )

    def _append_native_row(self, row):
        approval = self._active_action_review
        if approval is not None and row.get("source") == "SYSTEM0_POLICY":
            index = approval["executed_steps"]
            if not np.array_equal(
                np.asarray(row["action"]), np.asarray(approval["actions_qpos"][index])
            ):
                raise RuntimeError(
                    "Executed SYSTEM0 command does not match the approved action"
                )
            approval["executed_actions_qpos"].append(np.asarray(row["action"]).tolist())
            approval["executed_steps"] += 1
            approval["end_step"] = int(self.task.take_action_cnt)
            if approval["executed_steps"] == approval["requested_steps"]:
                self._active_action_review = None
            write_json(self.output / "system0_action_reviews.json", self.action_reviews)
        return super()._append_native_row(row)

    def run_until_event(
        self, *, request_id, reason, steps=None, proposal_id=None, prediction=None
    ):
        evidence = (self.current_event or {}).get("closure_evidence") or (
            self.current_event or {}
        ).get("evidence", {})
        if steps is None and any(
            evidence.get(key) for key in ("trends", "closures", "presses", "releases")
        ):
            raise ValueError(
                "An interaction review requires an assessed concrete action prefix or takeover"
            )
        if steps is not None:
            approval = self._validate_action_approval(
                request_id=request_id,
                steps=steps,
                proposal_id=proposal_id,
                prediction=prediction,
            )
            approval["reason"] = reason
            self.action_reviews.append(approval)
            self._active_action_review = approval
            write_json(self.output / "system0_action_reviews.json", self.action_reviews)
        elif proposal_id is not None or prediction is not None:
            raise ValueError("An assessed action release requires explicit steps")
        original_take_action = self.task.take_action

        def assessed_take_action(action, *args, **kwargs):
            approval = self._active_action_review
            if approval is not None and (
                not np.array_equal(
                    np.asarray(action),
                    np.asarray(approval["actions_qpos"][approval["executed_steps"]]),
                )
            ):
                raise RuntimeError(
                    "Refusing to execute a different action than GPT reviewed"
                )
            return original_take_action(action, *args, **kwargs)

        self.task.take_action = assessed_take_action
        try:
            return super().run_until_event(
                request_id=request_id, reason=reason, steps=steps
            )
        finally:
            self.task.take_action = original_take_action
            self._active_action_review = None

    def publish(self, reason):
        packet = super().publish(reason)
        packet["direct_control_contract"]["unexecuted_system0_proposal_provided"] = (
            packet.get("system0_proposal") is not None
        )
        packet["system0_action_review_contract"] = dict(
            candidate_scope="current reviewed robot commands, System0 ownership only",
            before_explicit_keep="read current system0_proposal; assess selected prefix effects; bind proposal_id",
            required_prediction_fields=[
                "robot_motion",
                "object_effect",
                "contact_risk",
                "goal_effect",
            ],
            omitted_non_grasp_steps="semantic approval resumes delegated ordinary System0 until a real trigger",
            execution="exact assessed qpos prefix; discard remaining suffix; zero-action replan32",
            direct_recovery="exclusive GPT EEF; no System0 future intent supplied",
            future_object_simulation=False,
            ground_truth_objects=False,
        )
        self.packet = packet
        self._rewrite_packet(packet)
        return packet

    @staticmethod
    def _history_observation(packet):
        result = EventGatedContactSession._history_observation(packet)
        result["system0_action_review_contract"] = packet.get(
            "system0_action_review_contract"
        )
        return result

    def setup(self):
        packet = super().setup()
        path = self.output / "combined_manifest.json"
        manifest = json.loads(path.read_text())
        manifest.update(
            system0_action_review=True,
            action_review_scope="System0-only current reviewed robot intent; none during direct",
        )
        write_json(path, manifest)
        return packet

    def _finish(self, reason, *, early_stop=False):
        result = super()._finish(reason, early_stop=early_stop)
        result.update(
            system0_action_review=True,
            assessed_action_prefixes=len(self.action_reviews),
        )
        write_json(self.output / "result.json", result)
        return result
