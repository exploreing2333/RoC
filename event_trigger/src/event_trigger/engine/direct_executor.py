from __future__ import annotations
import json
import numpy as np
from scipy.spatial.transform import Rotation
from event_trigger.engine.combined_session import write_json
from event_trigger.engine.closing_phase import closing_phase_evidence
from event_trigger.engine.event_supervisor import ThreeEventDirectSession


class CorrectiveDirectSession(ThreeEventDirectSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.direct_grasp:
            raise ValueError("Corrective direct requires the no-proposal direct mode")
        self._approved_actuation_phases = set()
        self._release_watch = {}

    def _command_edges(self, closing):
        actions = list(self.model.pending_actions)
        previous = list(self._grippers())
        events = []
        for offset, action in enumerate(actions):
            values = [float(action[6]), float(action[13])]
            for index, arm in enumerate(("left", "right")):
                crossed = (
                    previous[index] >= 0.5 and values[index] < 0.5
                    if closing
                    else previous[index] < 0.5 and values[index] >= 0.5
                )
                if crossed:
                    key = (self._chunk_serial, arm, int(self.model.step_count) + offset)
                    events.append(
                        dict(
                            arm=arm,
                            action_offset=offset,
                            command_before=previous[index],
                            command_after=values[index],
                            key=list(key),
                        )
                    )
            previous = values
        return events

    @staticmethod
    def _opening_onset(edge, actions, current):
        index = 0 if edge["arm"] == "left" else 1
        column = 6 if index == 0 else 13
        valley = float(current[index])
        for offset, action in enumerate(actions[: int(edge["action_offset"]) + 1]):
            value = float(action[column])
            valley = min(valley, value)
            if value - valley >= 0.02 - 1e-09:
                return offset
        return int(edge["action_offset"])

    def _release_feedback_event(self):
        if self.owner != "system0":
            return None
        openings = list(self._grippers())
        feedback = []
        for arm, watch in list(self._release_watch.items()):
            index = 0 if arm == "left" else 1
            phase = 2 if openings[index] >= 0.95 else 1 if openings[index] >= 0.5 else 0
            if phase > watch["reported_phase"]:
                watch["reported_phase"] = phase
                feedback.append(
                    dict(
                        arm=arm,
                        opening_command=openings[index],
                        command_phase=phase,
                        opening_started_step=watch["start_step"],
                    )
                )
                if phase == 2:
                    self._release_watch.pop(arm)
        if feedback:
            return dict(
                type="POST_RELEASE_REVIEW",
                layer="ACTION",
                blocking=True,
                evidence=dict(
                    release_feedback=feedback,
                    source="executed robot opening command only",
                    actual_release_requires_rgb=True,
                ),
            )
        return None

    def _operation_event(self):
        if self.owner != "system0":
            return None
        feedback = self._release_feedback_event()
        if feedback:
            return feedback
        actions = list(self.model.pending_actions)
        openings = list(self._grippers())
        for edge in self._command_edges(closing=True):
            onset = closing_phase_evidence(edge, actions, openings)
            for phase, offset in (
                ("narrowing", onset["narrowing_action_offset"]),
                ("closure", edge["action_offset"]),
            ):
                if phase == "narrowing" and edge["action_offset"] == 0:
                    continue
                phase_key = (*edge["key"], phase)
                if phase_key in self._approved_actuation_phases or offset > 0:
                    continue
                return dict(
                    type="PRE_GRASP_REVIEW",
                    layer="ACTION",
                    blocking=True,
                    evidence=dict(
                        scan_scope="near_execution_command_phase",
                        closures=[dict(onset, phase=phase, phase_key=list(phase_key))],
                        current_grippers=openings,
                        actual_closure_not_yet_executed=True,
                    ),
                )
        return self._pre_release_event()

    def _pre_release_event(self):
        if self.owner != "system0":
            return None
        actions = list(self.model.pending_actions)
        openings = list(self._grippers())
        for edge in self._command_edges(closing=False):
            phase_key = (*edge["key"], "opening")
            if phase_key in self._approved_actuation_phases:
                continue
            offset = self._opening_onset(edge, actions, openings)
            if offset == 0:
                return dict(
                    type="PRE_RELEASE_REVIEW",
                    layer="ACTION",
                    blocking=True,
                    evidence=dict(
                        scan_scope="near_execution_opening_onset",
                        releases=[
                            dict(
                                edge,
                                opening_action_offset=offset,
                                phase_key=list(phase_key),
                            )
                        ],
                        current_grippers=openings,
                        actual_release_requires_rgb=True,
                    ),
                )
        return None

    def run_until_event(self, *, request_id, reason):
        if request_id != self.request_id:
            raise ValueError("Stale GPT response request_id")
        prior = self.current_event or {}
        evidence = prior.get("closure_evidence") or prior.get("evidence", {})
        for item in evidence.get("closures", []) + evidence.get("releases", []):
            if "phase_key" in item:
                self._approved_actuation_phases.add(tuple(item["phase_key"]))
        for item in evidence.get("releases", []):
            self._release_watch[item["arm"]] = dict(
                start_step=int(self.task.take_action_cnt), reported_phase=0
            )
        return super().run_until_event(request_id=request_id, reason=reason)

    def start_takeover(self, **kwargs):
        result = super().start_takeover(**kwargs)
        self._release_watch.clear()
        return result

    @staticmethod
    def _robot_tool_geometry(eef):
        geometry = {}
        for arm in ("left", "right"):
            q = np.asarray(eef[arm]["quaternion_wxyz"], dtype=float)
            rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            position = np.asarray(eef[arm]["position"], dtype=float)
            geometry[arm] = dict(
                nominal_gripper_center_world_m=(
                    position + rotation[:, 0] * 0.12
                ).tolist(),
                tool_forward_world=rotation[:, 0].tolist(),
                closing_axis_world=rotation[:, 1].tolist(),
            )
        return geometry

    def publish(self, reason):
        packet = super().publish(reason)
        packet["protocol"] = "near-actuation/exclusive-direct.v2"
        packet["robot_tool_geometry"] = dict(
            source="measured native robot EEF plus fixed robot TCP offset and axes",
            object_ground_truth_used=False,
            arms=self._robot_tool_geometry(packet["current_eef"]),
            interpretation="nominal tool geometry, not object location or contact proof",
        )
        packet["direct_control_contract"].update(
            grasp_event="before meaningful narrowing and again immediately before closing crossing",
            release_event="before meaningful opening; actual-command phase feedback afterwards",
            pose_default="hold each current continuous gripper command",
            gripper_control="separate gripper_commands: hold/open/close; omitted means hold",
        )
        self.packet = packet
        self._rewrite_packet(packet)
        return packet

    def setup(self):
        packet = super().setup()
        path = self.output / "combined_manifest.json"
        manifest = json.loads(path.read_text())
        manifest.update(
            corrective_direct=True,
            trigger_classes=[
                "gripper_actuation",
                "subtask_transition",
                "progress_anomaly",
            ],
            gripper_review="near actuation onset/crossing and opening feedback",
            gripper_default="hold current continuous command",
            future_system0_proposal_provided=False,
        )
        write_json(path, manifest)
        return packet

    def _resolve_gripper_commands(self, response):
        commands = response.get("gripper_commands", {})
        if not isinstance(commands, dict) or set(commands) - {"left", "right"}:
            raise ValueError(
                "gripper_commands must contain only left/right hold/open/close"
            )
        measured = list(self._grippers())
        targets = response.get("target")
        if not isinstance(targets, dict) or set(targets) != {"left", "right"}:
            raise ValueError("Explicit left and right native EEF pose targets required")
        normalized = {}
        for index, arm in enumerate(("left", "right")):
            target = targets[arm]
            if not isinstance(target, dict) or set(target) != {
                "position",
                "quaternion_wxyz",
            }:
                raise ValueError(
                    "Pose targets contain only position/quaternion_wxyz; use separate gripper_commands"
                )
            command = commands.get(arm, "hold")
            if command not in ("hold", "open", "close"):
                raise ValueError("Gripper command must be hold, open or close")
            opening = (
                float(measured[index])
                if command == "hold"
                else 1.0
                if command == "open"
                else 0.0
            )
            normalized[arm] = dict(
                target, gripper_opening=opening, gripper_closed=bool(opening < 0.5)
            )
        return dict(response, target=normalized)

    def run_gpt_eef(self, response):
        return super().run_gpt_eef(self._resolve_gripper_commands(response))
