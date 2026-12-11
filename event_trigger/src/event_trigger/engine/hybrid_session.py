from __future__ import annotations
import json
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
from event_trigger.history_io import append_record
from event_trigger.engine.candidate_review import ActionReviewDirectSession
from event_trigger.engine.combined_session import write_json
from event_trigger.engine.event_session import EventDrivenSession
from event_trigger.engine.event_supervisor import ThreeEventDirectSession

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
EXPERIENCE_SOURCES = ("SYSTEM0_POLICY", "GPT_ACTION", "GPT_RETURN_INITIAL_JOINTS")


def requires_action_prefix(event):
    """A current operation cue requires actor-selected execution length."""
    event = event or {}
    evidence = event.get("closure_evidence") or event.get("evidence") or {}
    return any(
        evidence.get(key) for key in ("trends", "closures", "presses", "releases")
    )


def system0_decisions(event, *, grasp=None, step_id=None):
    if grasp is not None:
        modes = [
            "approve",
            "edit",
            "eef",
            "keep_system0",
            "takeover",
            "repair_semantics",
            "stop",
        ]
        press_arms = {
            arm for arm, goal in grasp.get("goals", {}).items() if goal == "press"
        }
        press_pending = any(
            not grasp.get("press_motion", {}).get(arm, {}).get("retreated")
            for arm in press_arms | grasp.get("press_motion", {}).keys()
        )
        if "press_retreat_available" in grasp:
            press_pending = not grasp["press_retreat_available"]
        release_pending = any(
            goal == "release" and not grasp.get("release_handback_options", {}).get(arm)
            for arm, goal in grasp.get("goals", {}).items()
        )
        if step_id <= grasp["entry_step_id"] or press_pending or release_pending:
            modes.remove("keep_system0")
        return modes
    modes = [
        "keep_system0",
        "approve",
        "edit",
        "eef",
        "takeover",
        "complete_subtask",
        "repair_semantics",
        "stop",
    ]
    if requires_action_prefix(event):
        modes.remove("keep_system0")
    return modes


class HybridDirectSession(ActionReviewDirectSession):
    """Persistent hybrid ownership, exact execution and shared episode evidence."""

    def __init__(self, *args, **kwargs):
        self._init_experience()
        kwargs.update(
            full_goal_ownership=True,
            direct_grasp=True,
            deliver_system0_history=True,
            index_system0_history=False,
            system0_edge_continuation_steps=0,
            require_initial_joint_return=True,
            require_verified_preclosure=False,
            grasp_trend_prefix=True,
            system0_max_approved_steps=32,
        )
        super().__init__(*args, **kwargs)

    def _init_experience(self):
        self._experience = []
        self._experience_dirty = True
        self._experience_manifest_writes = 0
        self._experience_manifest_seconds = 0.0
        self._experience_delivered = 0
        self._experience_before = None
        self._policy_history = []
        self._chunks = []
        self._full_preview = False
        self._eef_request = None
        self._last_eef_feedback = None
        self._contact_review_after_prefix = False
        self._grasp_continuation = None
        self._hybrid_active = False
        self._contact_risk_approval = None
        self._closing_intent_state = None
        self._contact_monitor = "release"

    def _begin_eef_request(self, source, response):
        self._last_eef_feedback = None
        self._eef_request = dict(
            source=source,
            request_id=response["request_id"],
            start_step=int(self.task.take_action_cnt),
            requested_steps=int(response["steps"]),
            prior_proposal=getattr(self.native.controller, "last_proposal", None),
        )
        if response.get("until_target") is True:
            self._eef_request["until_target"] = True

    def _eef_feedback(self, *, row=None):
        """Report the actual own-robot attempt; never infer object contact."""
        from event_trigger.policy_agent.robot_control.control import pose_errors
        from event_trigger.policy_agent.robodojo.robodojo_server.action_edit_kinematics import (
            transform,
        )

        request = self._eef_request
        proposal = getattr(self.native.controller, "last_proposal", None)
        if request is None or proposal is None or proposal is request["prior_proposal"]:
            return None
        measured = self._eef_summary()
        errors = {}
        for arm in ("left", "right"):
            (actual, target) = (measured[arm], proposal["targets"][arm])
            (p, r) = pose_errors(
                transform(actual["position"], actual["quaternion_wxyz"]),
                transform(target["position"], target["quaternion_wxyz"]),
            )
            errors[arm] = dict(
                position_error_m=p,
                rotation_error_rad=r,
                delta_position_world_m=(
                    np.asarray(target["position"]) - np.asarray(actual["position"])
                ).tolist(),
            )
        status = (
            row.get("controller_status")
            if row is not None
            else self.native.controller.last_status
        )
        execution = status if status is not None and "executed" in status else None
        end = int(self.task.take_action_cnt)
        feedback = dict(
            schema="hybrid.own_eef_feedback.v1",
            source=request["source"],
            request_id=request["request_id"],
            start_step=request["start_step"],
            end_step=end,
            requested_steps=request["requested_steps"],
            executed_steps=end - request["start_step"],
            frame="world",
            reference_point="native_eef",
            last_attempt=dict(
                targets=proposal["targets"],
                ik_diagnostics=proposal["diagnostics"],
                ik_controller_status=proposal["controller_status"],
                execution_status=execution,
                measured_eef=measured,
                target_error=errors,
            ),
        )
        if request.get("until_target"):
            from .direct_waypoint import target_feedback

            feedback["waypoint"] = target_feedback(measured, proposal["targets"])
            feedback["steps_are_maximum_budget"] = True
        if request.get("transport_execution") is not None:
            feedback["transport_execution"] = deepcopy(request["transport_execution"])
        if request.get("endpoint_release") is not None:
            feedback["endpoint_release"] = deepcopy(request["endpoint_release"])
        return deepcopy(feedback)

    def _system0_prefix_max_steps(self, remaining_steps):
        if self._full_preview:
            return len(self.model.pending_actions)
        return min(int(remaining_steps), len(self.model.pending_actions))

    def _system0_proposal_summary(self, directory):
        self._full_preview = True
        try:
            proposal = super()._system0_proposal_summary(directory)
        finally:
            self._full_preview = False
        if proposal is not None:
            proposal["tool_body_geometry"] = self._measured_tool_body_geometry()
            proposal.update(
                schema="hybrid.robot_intent.v1",
                execution_limit=self._system0_prefix_max_steps(
                    int(self.task.step_lim - self.task.take_action_cnt)
                ),
                interpretation="Complete UNEXECUTED SYSTEM0 robot intent. Review primarily from the current main view and exact candidate; wrists and optional same-episode history supplement the assessment. Release a selected prefix, correct it, or take direct control based on plausible harmful target-state/task deviation. Each assessed prefix/edit discards its suffix and freshly replans without extra actuation. FK/nominal TCP do not prove contact; no future object simulation.",
            )
            write_json(directory / "system0_action_review.json", proposal)
            self._archive_chunk(proposal)
        return proposal

    def _measured_tool_body_geometry(self):
        """Own cooked collision-shape bounds relative to measured native EEF.

        No scene objects, camera parameters, future contacts or physics steps.
        An enclosing box is a body extent, never a usable pad or contact oracle.
        Finger opening is the measured joint value, not command-to-gap guessing.
        """
        from event_trigger.policy_agent.robodojo.robodojo_server.action_edit_kinematics import (
            transform,
        )

        native = self.native
        checker = getattr(getattr(native, "controller", None), "collisions", None)
        if checker is None:
            return None
        qpos = native.entity.get_qpos()
        poses = checker.fk(qpos)
        measured = self._eef_summary()
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        arms = {}
        for arm in ("left", "right"):
            relative = (
                np.linalg.inv(
                    transform(
                        measured[arm]["position"], measured[arm]["quaternion_wxyz"]
                    )
                )
                @ native.root_transform
            )
            joints = [item[0] for item in getattr(native.robot, f"{arm}_gripper")]
            links = {joint.child_link.get_name(): "moving_finger" for joint in joints}
            camera = getattr(native.robot, f"{arm}_camera")
            links[camera.get_name()] = "fixed_camera_housing"
            bodies = []
            for shape in checker.shapes:
                if shape["link"] not in links:
                    continue
                local = relative @ poses[shape["link"]] @ shape["offset"]
                corners = (
                    local[:3, :3] @ (shape["center"] + signs * shape["half"]).T
                ).T + local[:3, 3]
                eef_world = transform(
                    measured[arm]["position"], measured[arm]["quaternion_wxyz"]
                )
                world_corners = (eef_world[:3, :3] @ corners.T).T + eef_world[:3, 3]
                bodies.append(
                    dict(
                        link=shape["link"],
                        kind=links[shape["link"]],
                        bounds_in_native_eef_m=[
                            corners.min(axis=0).tolist(),
                            corners.max(axis=0).tolist(),
                        ],
                        measured_bounds_world_m=[
                            world_corners.min(axis=0).tolist(),
                            world_corners.max(axis=0).tolist(),
                        ],
                    )
                )
            arms[arm] = dict(
                bodies=bodies,
                measured_finger_joints_m={
                    joint.get_name(): float(
                        qpos[checker.joint_names.index(joint.get_name())]
                    )
                    for joint in joints
                },
            )
        return dict(
            arms=arms,
            frame="measured_native_eef_local",
            source="own robot cooked collision shapes and measured joints",
            interpretation="Enclosing body bounds, NOT inner pad surfaces, object pose, clearance or contact proof. Recompute future body motion from candidate rotation/translation and opposing finger axes; commands do not prove measured future gap.",
            object_state_used=False,
            camera_calibration_used=False,
            future_physics_used=False,
        )

    def _validate_action_approval(self, **kwargs):
        decision = kwargs.pop("decision", None) or (
            getattr(self, "_mixed_response", None) or {}
        ).get("mode", "keep_system0")
        if decision not in ("keep_system0", "approve", "edit", "eef", "takeover"):
            raise ValueError("Unknown original/corrected candidate review operation")
        n = kwargs.get("steps")
        limit = self._system0_prefix_max_steps(
            int(self.task.step_lim - self.task.take_action_cnt)
        )
        if type(n) is not int or not 1 <= n <= limit:
            raise ValueError(
                "Select a positive prefix within the valid current chunk and native horizon"
            )
        snapshot = self._action_review_snapshot
        if snapshot is not None:
            queued = list(self.model.pending_actions)
            if len(queued) != len(snapshot["actions"]) or any(
                (
                    not np.array_equal(np.asarray(a), b)
                    for (a, b) in zip(queued, snapshot["actions"])
                )
            ):
                raise ValueError(
                    "Full reviewed SYSTEM0 chunk changed; assess its new intent"
                )
        prediction = kwargs.get("prediction")
        if (
            not isinstance(prediction, dict)
            or not isinstance(prediction.get("contact_geometry"), str)
            or (not prediction["contact_geometry"].strip())
        ):
            from event_trigger.policy_agent.robodojo.io import ControllerContractError

            raise ControllerContractError(
                "Host action approval is missing its mapped outcome/intent assessment"
            )
        if isinstance(prediction.get("assessment"), dict):
            mapped = {
                k: prediction[k]
                for k in ("robot_motion", "object_effect", "goal_effect")
            }
            mapped["contact_risk"] = prediction["contact_geometry"]
            approval = super()._validate_action_approval(
                **dict(kwargs, prediction=mapped)
            )
            approval.update(
                decision=decision,
                prediction=deepcopy(prediction),
                decision_scope="selected_candidate_prefix"
                if decision in ("keep_system0", "approve")
                else "corrected_candidate_prefix",
                native_remaining_at_approval=int(
                    self.task.step_lim - self.task.take_action_cnt
                ),
            )
            return approval
        from event_trigger.policy_agent.robodojo.io import ControllerContractError

        raise ControllerContractError(
            "Host action approval lost its validated assessment"
        )

    def start_takeover(
        self, *, request_id, reason, evidence, proposal_id=None, prediction=None
    ):
        self._check_evidence(evidence)
        review = self._validate_action_approval(
            request_id=request_id,
            steps=self._system0_prefix_max_steps(
                int(self.task.step_lim - self.task.take_action_cnt)
            ),
            proposal_id=proposal_id,
            prediction=prediction,
            decision="takeover",
        )
        from .direct_escalation import validate

        validate(
            self, dict(reason=reason, assessment=(prediction or {}).get("assessment"))
        )
        evidence = dict(
            evidence,
            proposal_id=review["proposal_id"],
            prediction=deepcopy(review["prediction"]),
        )
        self._contact_review_after_prefix = False
        self._grasp_continuation = None
        return super().start_takeover(
            request_id=request_id, reason=reason, evidence=evidence
        )

    def _archive_chunk(self, proposal=None):
        if self.owner != "system0" or not self.model.pending_actions:
            return
        serial = self._chunk_serial
        if any((c["source_chunk_serial"] == serial for c in self._chunks)):
            return
        actions = [np.asarray(a).tolist() for a in self.model.pending_actions]
        directory = self.output / "experience/chunks"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"system0_{serial:06d}.json"
        record = dict(
            chunk_id=f"system0_{serial:06d}",
            source="SYSTEM0_POLICY",
            source_chunk_serial=serial,
            start_tick=int(self.task.take_action_cnt),
            actions_qpos=actions,
            subtask=self._condition_summary(),
            path=str(path),
            record_type="planned_robot_intent",
        )
        if proposal is not None:
            record["robot_intent"] = proposal
        write_json(path, record)
        self._chunks.append(record)
        self._experience_dirty = True
        append_record(self.output / "experience/chunks.jsonl", record)

    def _check_evidence(self, evidence):
        if (
            not isinstance(evidence, dict)
            or not str(evidence.get("reason", "")).strip()
        ):
            raise ValueError("Explicit visual evidence reason required")
        paths = evidence.get("observation_paths", [])
        latest = (
            self.output
            / "observations"
            / f"{self.observation_index - 1:04d}"
            / "observation.json"
        )
        if str(latest) not in paths:
            raise ValueError("Evidence must include the latest actual observation path")
        roots = [
            (self.output / "observations").resolve(),
            (self.output / "experience/transitions").resolve(),
        ]
        for raw in paths:
            path = Path(raw).resolve()
            if not path.is_file() or not any(
                (path.is_relative_to(root) for root in roots)
            ):
                raise ValueError("Evidence reference outside this episode")

    def _prepare_fresh_system0_proposal(self):
        super()._prepare_fresh_system0_proposal()
        self._archive_chunk()

    def _replan_from_ingested_observation(self, condition):
        super()._replan_from_ingested_observation(condition)
        self._archive_chunk()

    def _write_system0_experience_manifest(self):
        return None

    def _write_experience(self):
        started = time.monotonic()
        write_json(
            self.output / "experience/manifest.json",
            dict(
                schema="hybrid.executed_experience.v1",
                current_episode_only=True,
                ordering="actual native ACK order",
                outcome_labels_used=False,
                transitions=self._experience,
                chunks=self._chunks,
            ),
        )
        self._experience_manifest_writes += 1
        self._experience_manifest_seconds += time.monotonic() - started
        self._experience_dirty = False

    def _flush_history(self):
        if self._experience_dirty:
            self._write_experience()
        super()._flush_history()

    def _record_experience(self, row, before):
        step = int(row["step_id"])
        if self._experience and self._experience[-1]["after_step_id"] >= step:
            raise RuntimeError(
                "Experience must contain each native action exactly once"
            )
        after = self._system0_observation_snapshot()
        if before["step_id"] != step - 1 or after["step_id"] != step:
            raise RuntimeError(
                "Experience observation/action/observation boundaries differ"
            )
        directory = self.output / "experience/transitions" / f"step_{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        pairs = {}
        for phase, state in (("before", before), ("after", after)):
            pairs[phase + "_images"] = []
            for camera in CAMERAS:
                path = directory / f"{phase}_{camera}.png"
                self._save_rgb(path, state["images"][camera])
                pairs[phase + "_images"].append(dict(camera=camera, path=str(path)))
        chunk = next(
            (
                c
                for c in reversed(self._chunks)
                if c["source_chunk_serial"] == self._chunk_serial
            ),
            None,
        )
        ticks = int(row["physics_substeps"])
        entry = dict(
            transition_id=f"native_{step - 1:06d}_{step:06d}",
            before_step_id=step - 1,
            after_step_id=step,
            source=row["source"],
            executed_action=np.asarray(row["action"]).tolist(),
            action_type="qpos",
            target=row.get("target"),
            controller_status=row.get("controller_status"),
            eef_control_feedback=row.get("eef_control_feedback"),
            before_state=np.asarray(before["current_state"]).tolist(),
            after_state=np.asarray(after["current_state"]).tolist(),
            before_eef=before["current_eef"],
            after_eef=after["current_eef"],
            measured_eef_motion=self._eef_motion(
                before["current_eef"], after["current_eef"]
            ),
            physics_substeps=ticks,
            simulation_duration_s=ticks * float(self.task.scene.get_timestep()),
            chunk_id=chunk["chunk_id"]
            if row["source"] in {"SYSTEM0_POLICY"} and chunk
            else None,
            **pairs,
        )
        self._experience.append(entry)
        self._experience_dirty = True
        append_record(self.output / "experience/transitions.jsonl", entry)
        return after

    def _record_system0_step_experience(self, row, before):
        self._record_experience(row, before)

    def _append_native_row(self, row):
        if row["source"] in {"GPT_ACTION"}:
            row["eef_control_feedback"] = self._eef_feedback(row=row)
        if row["source"] in {"GPT_ACTION", "GPT_RETURN_INITIAL_JOINTS"}:
            result = ThreeEventDirectSession._append_native_row(self, row)
        else:
            result = super()._append_native_row(row)
        if row["source"] in {"GPT_ACTION", "GPT_RETURN_INITIAL_JOINTS"}:
            if self._experience_before is None:
                raise RuntimeError(
                    "A direct action requires its actual before observation"
                )
            self._experience_before = self._record_experience(
                row, self._experience_before
            )
        return result

    def _record_policy_segment(self, source, response, operation):
        start = len(self._experience)
        start_tick = int(self.task.take_action_cnt)
        try:
            return operation()
        finally:
            entries = self._experience[start:]
            if entries:
                actual = entries
                number = len(self._policy_history)
                path = self.output / f"execution_{number:03d}.npz"
                actions = np.asarray([e["executed_action"] for e in actual], np.float32)
                np.savez_compressed(
                    path,
                    actions=actions,
                    states=np.asarray([e["after_state"] for e in actual], np.float32),
                )
                self._policy_history.append(
                    dict(
                        decision=number,
                        start_tick=actual[0]["before_step_id"],
                        end_tick=actual[-1]["after_step_id"],
                        response=response,
                        executed_steps=len(actual),
                        source=source,
                        source_detail=response["mode"],
                        prediction_id=None,
                        execution_path=str(path),
                        executed_gripper_closed=(actions[:, [6, 13]] < 0.5).tolist(),
                        transition_ids=[e["transition_id"] for e in actual],
                        chunk_ids=list(
                            dict.fromkeys(
                                (e["chunk_id"] for e in actual if e["chunk_id"])
                            )
                        ),
                        terminal=bool(self._terminal()),
                        native_success=bool(self.task.eval_success),
                    )
                )
                write_json(self.output / "policy_history.json", self._policy_history)

    def _current_grasp_continuation(self):
        return None

    def _begin_grasp_continuation(self):
        return None

    def _continue_grasp_event(self, event):
        return event

    def run_until_event(self, **kwargs):
        self._last_eef_feedback = None
        selected_steps = kwargs.get("steps")
        limit = self._system0_prefix_max_steps(
            int(self.task.step_lim - self.task.take_action_cnt)
        )
        evidence = (self.current_event or {}).get("closure_evidence") or (
            self.current_event or {}
        ).get("evidence", {})
        if selected_steps is not None and kwargs.get("prediction") is None:
            raise ValueError(
                "A selected prefix requires a current-candidate prediction"
            )
        if (
            requires_action_prefix(self.current_event)
            or kwargs.get("prediction") is not None
        ):
            kwargs = dict(
                kwargs, steps=limit if selected_steps is None else selected_steps
            )
        reviewed_prefix = type(selected_steps) is int and 1 <= selected_steps <= limit
        self._contact_review_after_prefix = (
            reviewed_prefix and self._begin_grasp_continuation() is not None
        )
        if not self._contact_review_after_prefix:
            self._grasp_continuation = None
        if (
            kwargs.get("steps") is None
            and kwargs.get("prediction") is None
            and not requires_action_prefix(self.current_event)
            and kwargs.get("proposal_id") is not None
        ):
            snapshot = self._action_review_snapshot
            if (
                snapshot is None
                or kwargs["proposal_id"] != snapshot["proposal"]["proposal_id"]
            ):
                raise ValueError(
                    "Stale proposal identifier in ordinary SYSTEM0 delegation"
                )
            kwargs = dict(kwargs)
            kwargs.pop("proposal_id")
        return self._record_policy_segment(
            "SYSTEM0_POLICY",
            getattr(self, "_mixed_response", None)
            or dict(mode="keep_system0", **kwargs),
            lambda: super(HybridDirectSession, self).run_until_event(**kwargs),
        )

    def _fresh_pre_action_event(self):
        self._current_grasp_continuation()
        from .press_lowpoint import rearm_successor_after_loading

        rearm_successor_after_loading(self)
        before = len(self.system0_prefix_replans)
        event = super()._fresh_pre_action_event()
        if (
            self._contact_review_after_prefix
            and len(self.system0_prefix_replans) > before
        ):
            self._contact_review_after_prefix = False
            event = self._continue_grasp_event(event)
            if event is None:
                return None
            event["prefix_replan"] = self.system0_prefix_replans[-1]
            self.system0_prefix_replans[-1].update(
                gpt_review_trigger=event["type"],
                resumed_normal_system0_without_review=False,
            )
            write_json(
                self.output / "system0_prefix_replans.json", self.system0_prefix_replans
            )
        return event

    def _mixed_request(self):
        snapshot = self._action_review_snapshot
        if snapshot is None:
            raise ValueError("Mixed control needs a current SYSTEM0 proposal")
        trajectory = [
            dict(
                index=row["queue_index"],
                **{
                    arm: dict(
                        row[arm],
                        gripper_opening=row[arm]["gripper_opening_command"],
                        gripper_closed=row[arm]["gripper_opening_command"] < 0.5,
                    )
                    for arm in ("left", "right")
                },
            )
            for row in snapshot["proposal"]["eef_trajectory"]
        ]
        return dict(
            request_id=self.request_id,
            step_id=int(self.task.take_action_cnt),
            gate_policy="failure-or-intent",
            policy_execution_limit=min(
                32, len(trajectory), int(self.task.step_lim - self.task.take_action_cnt)
            ),
            current_eef=self._eef_summary(),
            policy_eef_trajectory=trajectory,
        )

    @staticmethod
    def _assessment_prediction(assessment):
        from event_trigger.policy_agent.robodojo.skill.compact_assessment import is_compact

        if is_compact(assessment):
            # Legacy log columns share the actor's single motion/goal judgment.
            # Preserve the original five fields; no progress/completion facts,
            # separate predictions or new semantic state are manufactured.
            return dict(
                assessment=deepcopy(assessment),
                robot_motion=assessment["intent_evidence"],
                object_effect=assessment["execution_evidence"],
                contact_geometry=assessment["intent_evidence"],
                goal_effect=assessment["intent_evidence"],
                intent_projection="shared_actor_intent_evidence",
            )
        return dict(
            assessment=deepcopy(assessment),
            robot_motion=assessment["predicted_next_intent"],
            object_effect=assessment["execution_evidence"],
            contact_geometry=assessment["intent_evidence"],
            goal_effect=assessment["expected_next_intent"],
        )

    def _validate_mixed(self, response, *, takeover=False):
        from event_trigger.policy_agent.robodojo.robodojo_server.client import (
            validate_dual_response,
        )

        request = self._mixed_request()
        from .press_lowpoint import validate as validate_low_point

        request["reviewed_press_loading"] = validate_low_point(self, response)
        if "after_press_successor" in response:
            low = (self.packet.get("press_review") or {}).get("low_point") or {}
            request["offered_press_successor_id"] = low.get("after_motion_successor_id")
        checked = dict(response)
        if takeover:
            checked.update(
                mode="eef",
                steps=1,
                target={
                    a: dict(
                        request["current_eef"][a],
                        gripper_closed=bool(self._grippers()[i] < 0.5),
                    )
                    for (i, a) in enumerate(("left", "right"))
                },
            )
        if response["mode"] == "keep_system0" and "steps" in response and not takeover:
            checked["mode"] = "approve"
            validate_dual_response(checked, request)
        elif response["mode"] == "keep_system0" and not takeover:
            # Delegation carries an assessment, not a selected motion prefix.
            from event_trigger.policy_agent.robodojo.robodojo_server.gate_assessment import (
                validate_assessment,
            )
            from event_trigger.policy_agent.robodojo.robodojo_server.validation import (
                validate_public_language,
            )

            validate_assessment(checked, request)
            validate_public_language(checked)
        else:
            validate_dual_response(checked, request)
        if takeover:
            from .direct_escalation import validate

            validate(self, response)
        n = (
            self._system0_prefix_max_steps(
                int(self.task.step_lim - self.task.take_action_cnt)
            )
            if takeover
            or response["mode"] == "keep_system0"
            and "steps" not in response
            else response["steps"]
        )
        return self._validate_action_approval(
            request_id=response["request_id"],
            steps=n,
            proposal_id=response.get("proposal_id"),
            prediction=self._assessment_prediction(response["assessment"]),
            decision="takeover" if takeover else response["mode"],
        )

    def run_mixed_keep(self, response):
        if requires_action_prefix(self.current_event):
            raise ValueError(
                "This action review requires approve with explicit steps, or edit/eef/takeover; keep_system0 is ordinary delegation only"
            )
        self._validate_mixed(response)
        if response["assessment"]["intent_status"] == "misaligned":
            raise ValueError(
                "Ordinary System0 delegation cannot authorize explicitly misaligned task intent"
            )
        self._hybrid_active = False
        self._mixed_response = deepcopy(response)
        try:
            # Semantic/outcome approval delegates until the next actual event;
            # it is not a selected-prefix motion approval. Passing prediction
            # here implicitly selected the entire queue and suppressed later interaction cues.
            return self.run_until_event(
                request_id=response["request_id"],
                reason=response["reason"],
                proposal_id=response["proposal_id"],
            )
        finally:
            self._mixed_response = None

    def run_approved_policy(self, response):
        if response["mode"] != "approve":
            raise ValueError("Candidate prefix approval requires approve mode")
        self._validate_mixed(response)
        self._hybrid_active = True
        prediction = self._assessment_prediction(response["assessment"])
        self._mixed_response = deepcopy(response)
        try:
            return self.run_until_event(
                request_id=response["request_id"],
                reason=response["reason"],
                steps=response["steps"],
                proposal_id=response["proposal_id"],
                prediction=prediction,
            )
        finally:
            self._mixed_response = None

    def start_mixed_takeover(self, response):
        self._check_evidence(response.get("evidence"))
        self._validate_mixed(response, takeover=True)
        evidence = dict(
            response["evidence"],
            proposal_id=response["proposal_id"],
            assessment=deepcopy(response["assessment"]),
        )
        self._contact_review_after_prefix = False
        self._grasp_continuation = None
        return super().start_takeover(
            request_id=response["request_id"],
            reason=response["reason"],
            evidence=evidence,
        )

    def run_mixed_correction(self, response):
        from types import SimpleNamespace
        from event_trigger.policy_agent.robodojo.robodojo_server.client import RoboDojoTools

        review = self._validate_mixed(response)
        self._hybrid_active = True
        request = self._mixed_request()
        original = SimpleNamespace(fk=dict(trajectory=request["policy_eef_trajectory"]))
        targets = RoboDojoTools.correction_targets(original, response)
        from .press_recovery import targets as press_targets

        targets = press_targets(self, response, targets)
        self._last_eef_feedback = None
        self._experience_before = self._system0_observation_snapshot()
        try:
            reply = self._record_policy_segment(
                "GPT_ACTION",
                response,
                lambda: self._execute_system0_edit(response, review, targets),
            )
        finally:
            self._eef_request = None
            self._experience_before = None
        if reply.pop("_resume_reviewed_press", False):
            from .press_lowpoint import resume

            return resume(self, response)
        return reply

    def _execute_system0_edit(self, response, review, targets):
        self._record_review(
            request_id=response["request_id"],
            decision=response["mode"],
            reason=response["reason"],
        )
        self._begin_grasp_continuation()
        self.history[-1]["response"].update(deepcopy(response))
        discarded = self._discard_system0_suffix()
        self._contact_review_after_prefix = False
        start = int(self.task.take_action_cnt)
        segment = dict(
            segment=len(self.segments),
            source="GPT_ACTION",
            source_detail=response["mode"],
            start_step=start,
            requested_steps=len(targets),
            reason=response["reason"],
            proposal_id=review["proposal_id"],
            prediction=review["prediction"],
            candidate_review=review,
            response=deepcopy(response),
            discarded_system0_suffix=discarded,
            subtask_before=self._condition_summary(),
            steps=[],
        )
        last_status = None
        for target_index, target in enumerate(targets):
            if self._terminal():
                break
            from .press_recovery import before_target

            if not before_target(self, response, target_index, segment):
                break
            if not self._discarded_prepared_observation:
                self._ingest_before_external_action()
            current = self._eef_summary()
            from event_trigger.policy_agent.robot_control.control import pose_errors
            from event_trigger.policy_agent.robodojo.robodojo_server.action_edit_kinematics import (
                transform,
            )

            if any(
                (
                    p > 0.05 + 1e-10 or r > 0.35 + 1e-10
                    for (p, r) in (
                        pose_errors(
                            transform(
                                current[a]["position"], current[a]["quaternion_wxyz"]
                            ),
                            transform(
                                target[a]["position"], target[a]["quaternion_wxyz"]
                            ),
                        )
                        for a in ("left", "right")
                    )
                )
            ):
                last_status = dict(
                    executed=False, status="edited_target_exceeds_local_eef_bounds"
                )
                break
            self._begin_eef_request(
                "GPT_ACTION", dict(response, steps=1, target=target)
            )
            proposal = self.native.controller.propose(target)
            last_status = proposal.get("controller_status")
            if not proposal.get("accepted", True):
                break
            (before_physics, before_native) = (
                int(self.task.scene.physics_steps),
                int(self.task.take_action_cnt),
            )
            started = time.monotonic()
            from .press_lowpoint import endpoint_requirement

            endpoint = endpoint_requirement(self, response, target_index)
            self.native.controller._loading_endpoint = endpoint
            try:
                last_status = self.native.controller.execute(
                    self.task, proposal["action"]
                )
            finally:
                self.native.controller._loading_endpoint = None
            if not last_status.get("executed", False):
                break
            if int(self.task.take_action_cnt) != before_native + 1:
                raise RuntimeError(
                    "Edited SYSTEM0 command did not produce one native ACK"
                )
            self.model.step_count += 1
            self._discarded_prepared_observation = False
            self.native.last_obs = self.native.observation()
            self.native.video.append_data(self.native.mosaic(self.native.last_obs))
            row = dict(
                step_id=int(self.task.take_action_cnt),
                source="GPT_ACTION",
                source_detail=response["mode"],
                intervention_layer="ACTION",
                action=proposal["action"],
                target=target,
                controller_status=last_status,
                subtask=self._condition_summary(),
                physics_substeps=int(self.task.scene.physics_steps) - before_physics,
                wall_seconds=time.monotonic() - started,
                native_success=bool(self.task.eval_success),
            )
            segment["steps"].append(row)
            self._append_native_row(row)
            if not last_status.get("tracking_ok", False):
                break
        segment.update(
            end_step=int(self.task.take_action_cnt),
            executed_steps=int(self.task.take_action_cnt) - start,
            subtask_after=self._condition_summary(),
            controller_status=last_status,
            terminal=self._terminal(),
        )
        from .press_lowpoint import correction_finished

        correction_finished(self, response, segment)
        self.segments.append(segment)
        write_json(self.output / "segments.json", self.segments)
        if self._terminal():
            return dict(result=self._finish("native_terminal"), packet=None)
        self._prepare_fresh_system0_proposal()
        from .press_lowpoint import may_resume

        if may_resume(self, response, segment) and not response.get(
            "after_press_successor"
        ):
            return dict(result=None, packet=None, _resume_reviewed_press=True)
        self._next_event = self._continue_grasp_event(
            self._fresh_pre_action_event()
        ) or dict(
            type="SYSTEM0_EDIT_RESULT_REVIEW",
            layer="ACTION",
            blocking=True,
            evidence=dict(
                source="edited candidate execution feedback",
                controller_status=last_status,
                fresh_candidate=True,
            ),
        )
        return dict(result=None, packet=self.publish("edited_system0_contact_review"))

    def run_gpt_eef(self, response):
        self.native.controller.begin_eef_request(response["target"])
        self._begin_eef_request("GPT_ACTION", response)
        self._experience_before = self._system0_observation_snapshot()
        try:
            return self._record_policy_segment(
                "GPT_ACTION",
                response,
                lambda: super(HybridDirectSession, self).run_gpt_eef(response),
            )
        finally:
            self._experience_before = None
            self._eef_request = None
            self.native.controller.end_eef_request()

    def return_initial_joints(self, **kwargs):
        self._last_eef_feedback = None
        self._experience_before = self._system0_observation_snapshot()
        try:
            return self._record_policy_segment(
                "GPT_RETURN_INITIAL_JOINTS",
                dict(mode="return_initial_joints", **kwargs),
                lambda: super(HybridDirectSession, self).return_initial_joints(
                    **kwargs
                ),
            )
        finally:
            self._experience_before = None

    def _validate_direct_control_guard(self, response, current_eef, current_grippers):
        return None

    def _operation_event(self):
        if self.owner != "system0":
            return None
        current = np.clip(self._grippers(), 0.0, 1.0).tolist()
        goal = self._condition_summary() or {}
        context = (
            self.owner_epoch,
            goal.get("instance_id"),
            goal.get("committed_idx"),
            goal.get("current_subtask"),
        )
        from .closing_phase import update_observed, scan, CLOSING_COMPARISON_TOLERANCE

        self._closing_intent_state = update_observed(
            self._closing_intent_state, current, context
        )
        approval = self._active_action_review
        if (
            approval is not None
            and approval["source_chunk_serial"] == self._chunk_serial
            and approval["executed_steps"] < approval["requested_steps"]
        ):
            # These exact commands are already covered by the selected-prefix
            # review. Independent semantic/progress events remain active.
            return None
        remaining = max(0, int(self.task.step_lim - self.task.take_action_cnt))
        actions = list(self.model.pending_actions)[: min(32, remaining)]
        if not actions:
            return None
        closing_tolerance = CLOSING_COMPARISON_TOLERANCE
        trends = scan(
            self._closing_intent_state,
            actions,
            self._chunk_serial,
            self._approved_prefix_trends,
        )
        closures = [
            row
            for row in self._new_closure_events()
            if row["action_offset"] < len(actions)
        ]
        if not trends and not closures:
            return None
        return dict(
            type="PRE_GRASP_TREND_REVIEW",
            layer="ACTION",
            blocking=True,
            evidence=dict(
                scan_scope="current_valid_chunk_closing_trend",
                trends=trends,
                closures=closures,
                current_grippers=current,
                meaningful_drop=0.02,
                closing_comparison_tolerance=closing_tolerance,
                queued_grippers=[
                    [float(np.clip(a[6], 0, 1)), float(np.clip(a[13], 0, 1))]
                    for a in actions
                ],
                robot_intent_provided=True,
            ),
        )

    def publish(self, reason):
        # A semantic/progress event can arrive exactly as the queue empties.
        # Publish the current committed-stage candidate before asking for an
        # action assessment. This plans without executing or committing the
        # pending successor, and prevents a missing host proposal binding.
        # Base setup also publishes before transactional semantics are enabled.
        # Its first preview belongs to ThreeEventDirectSession.setup; only
        # replenish here after that initial observation has been ingested.
        if (
            self._last_ingested_identity is not None
            and self.owner == "system0"
            and self.awaiting_successor is None
            and not self._terminal()
            and not self.model.pending_actions
        ):
            self._prepare_fresh_system0_proposal()
        packet = super().publish(reason)
        for key in (
            "same_episode_system0_experience",
            "same_episode_system0_experience_index",
            "same_episode_direct_experience",
            "combined_policy_history",
            "direct_control_contract",
            "system0_prefix_contract",
            "system0_action_review_contract",
            "review_policy",
            "recovery",
        ):
            packet.pop(key, None)
        current = [i for i in packet["images"] if not i.get("source_camera")]
        delta = self._experience[self._experience_delivered :]
        packet["images"] = [
            dict(
                camera=f"history_{e['after_step_id']:06d}_{i['camera']}",
                source_camera=i["camera"],
                path=i["path"],
                role="executed_same_episode_observation",
                after_step_id=e["after_step_id"],
            )
            for e in delta
            if e["after_step_id"] != packet["step_id"]
            for i in e["after_images"]
        ] + current
        packet["protocol"] = "hybrid/interaction-mix.v1"
        packet["execution_mode"] = (
            "direct"
            if self.owner == "gpt"
            else "hybrid"
            if self._hybrid_active
            else "system0"
        )
        packet["episode_experience"] = dict(
            manifest_path=str(self.output / "experience/manifest.json"),
            policy_history_path=str(self.output / "policy_history.json"),
            transition_count=len(self._experience),
            delta_sequence=delta,
            current_episode_only=True,
            outcome_labels_used=False,
        )
        packet["control_contract"] = dict(
            events=[
                "acquisition_and_stage_press_review",
                "system05_semantics",
                "progress_anomaly",
            ],
            review_horizon="complete current SYSTEM0 chunk",
            system0_execution_limit=32,
            system0_decisions=["keep_system0", "approve", "edit", "eef", "takeover"],
            interaction_review="approve an aligned exact prefix1..32; use a shorter prefix for closer observation; edit/eef1..5 for correction; hand back after verified acquisition or completed press and retreat",
            chunk_end="discard suffix; fresh zero-action replan32; review only a fresh valid cue or independent semantic/progress event, otherwise resume ordinary System0",
            direct="exclusive EEF, actor-selected length and explicit dual-arm poses/gripper commands",
            handoff="whole approved System05 goal; exact initial joints; real System05 successor review",
            robot_intent_provided=packet.get("system0_proposal") is not None,
        )
        if self.awaiting_successor is not None:
            packet["allowed_decisions"] = self._successor_decisions()
        elif self.owner == "gpt":
            packet["allowed_decisions"] = [
                "eef",
                "return_initial_joints",
                "complete_subtask",
                "stop",
            ]
            own_bodies = self._measured_tool_body_geometry()
            if own_bodies is not None:
                for arm, data in packet["robot_tool_geometry"]["arms"].items():
                    data["measured_body_bounds"] = own_bodies["arms"][arm]["bodies"]
                    data["measured_finger_joints_m"] = own_bodies["arms"][arm][
                        "measured_finger_joints_m"
                    ]
        else:
            packet["allowed_decisions"] = system0_decisions(
                packet.get("supervisor_event")
            )
        feedback = self._eef_feedback()
        if feedback is not None:
            self._last_eef_feedback = feedback
        if (
            self._last_eef_feedback is not None
            and self._last_eef_feedback["end_step"] != packet["step_id"]
        ):
            self._last_eef_feedback = None
        packet["eef_control_feedback"] = self._last_eef_feedback
        packet["history_path"] = str(self.output / "policy_history.json")
        packet["supervisor_history_path"] = str(self.output / "history.json")
        from .direct_escalation import filter_decisions

        filter_decisions(self, packet)
        self.packet = packet
        self._rewrite_packet(packet)
        self._experience_delivered = len(self._experience)
        return packet

    @staticmethod
    def _history_observation(packet):
        result = EventDrivenSession._history_observation(packet)
        result.update(
            episode_experience=packet.get("episode_experience"),
            control_contract=packet.get("control_contract"),
            eef_control_feedback=packet.get("eef_control_feedback"),
        )
        return result

    def setup(self):
        packet = super().setup()
        self._write_experience()
        write_json(self.output / "policy_history.json", self._policy_history)
        path = self.output / "combined_manifest.json"
        manifest = self._current_manifest(json.loads(path.read_text()), packet)
        write_json(path, manifest)
        return packet

    def _current_manifest(self, previous, packet):
        manifest = {
            key: previous[key]
            for key in (
                "task",
                "seed",
                "baseline_episode_index",
                "checkpoint",
                "progress_config",
                "system0_horizon",
                "system0_replan_steps",
                "native_success_only",
                "no_gt_policy_input",
            )
            if key in previous
        }
        progress = dict(previous.get("progress_events", {}))
        progress.pop("deadlines", None)
        progress["oscillation"] = dict(
            window=32,
            min_range=0.25,
            significant_delta=0.02,
            min_reversals=3,
            persistence=8,
        )
        progress["persistent_recheck"] = "once per fresh SYSTEM0 proposal"
        manifest.update(
            schema="hybrid.session_manifest.v1",
            hybrid_direct=True,
            protocol=packet["protocol"],
            action_sources=list(EXPERIENCE_SOURCES),
            review_events=packet["control_contract"]["events"],
            control_contract=packet["control_contract"],
            fixed_periodic_review=False,
            progress_events=progress,
            meaningful_gripper_drop=0.02,
            review_horizon=32,
            system0_execution_limit=32,
            interaction_decision="acquisition_and_stage_press_review",
            gpt_release_length_selection=True,
            robot_intent_scope="complete chunk during SYSTEM0 ownership only",
            history_format="shared observation-action-observation and direct execution NPZ",
            gpt_context_protocol=dict(
                persistent_agent_thread=True,
                history_path=packet["history_path"],
                supervisor_history_path=packet["supervisor_history_path"],
                episode_experience_path=packet["episode_experience"]["manifest_path"],
                notes_path=packet.get("notes_path"),
                actor_delivery="current three RGB and previous executed segment; complete raw history available by path",
                full_diagnostics="observation_full.json",
                previous_observation_and_result=False,
            ),
            handoff="whole approved System05 goal; exact episode initial joints; actual System05 successor review and fresh SYSTEM0 replan",
            initial_joint_tolerance_rad=0.003,
            visibility_evaluation_rule="missing visibility does not authorize early termination; actor stop requires explicitly configured irreversible failure criteria",
            completion_proof="GPT assessment of actual RGB/ACK; host verifies identity and evidence references",
        )
        if packet.get("press_execution_profile"):
            manifest["press_execution_profile"] = deepcopy(
                packet["press_execution_profile"]
            )
        return manifest

    def _current_result(self, previous):
        result = {
            key: previous[key]
            for key in (
                "episode_id",
                "task",
                "seed",
                "native_success",
                "terminated",
                "truncated",
                "early_stopped",
                "reason",
                "native_actions",
                "model_steps",
                "segments",
                "gpt_interventions",
                "wall_seconds",
                "sensor_video",
                "physics_video",
                "gpt_reviews",
                "takeover_count",
                "completed_takeovers",
                "completion_events",
                "owner_at_end",
                "unresolved_takeover",
                "no_system0_execution_during_takeover",
                "successor_queries",
                "awaiting_successor_approval",
                "task_completion_review",
                "terminal_verification_entered",
                "terminal_verification_native_success",
                "agent_approved_task_complete",
            )
            if key in previous
        }
        counts = {
            source: sum((e["source"] == source for e in self._experience))
            for source in EXPERIENCE_SOURCES
        }
        result["last_native_action_source"] = (
            self._experience[-1]["source"] if self._experience else None
        )
        result.update(
            schema="hybrid.result.v1",
            hybrid_direct=True,
            experience_native_steps=len(self._experience),
            executed_steps_by_source=counts,
            review_horizon=32,
            system0_execution_limit=32,
            interaction_decision="acquisition_and_stage_press_review",
            gpt_release_length_selection=True,
            assessed_system0_chunks=len(self.action_reviews),
            system0_chunk_replans=len(self.system0_prefix_replans),
        )
        return result

    def _finish(self, reason, *, early_stop=False):
        result = self._current_result(super()._finish(reason, early_stop=early_stop))
        write_json(self.output / "result.json", result)
        return result
