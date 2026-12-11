from __future__ import annotations
import json
from event_trigger.engine.combined_session import write_json
from event_trigger.engine.direct_executor import CorrectiveDirectSession
from event_trigger.engine.closing_phase import closing_phase_evidence


class ApproachDirectSession(CorrectiveDirectSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._observation_due_step = None

    def _operation_event(self):
        event = super()._operation_event()
        if self.owner != "system0":
            return event
        if event and event["type"] != "PRE_GRASP_REVIEW":
            return event
        edges = self._command_edges(closing=True)
        approaches = []
        for edge in edges:
            key = (*edge["key"], "approach")
            if key not in self._approved_actuation_phases:
                approaches.append(dict(edge, phase="approach", phase_key=list(key)))
        if approaches:
            return dict(
                type="PRE_GRASP_APPROACH_REVIEW",
                layer="ACTION",
                blocking=True,
                evidence=dict(
                    scan_scope="gripper_edge_metadata_only",
                    closures=approaches,
                    current_grippers=list(self._grippers()),
                    actual_closure_not_yet_executed=True,
                ),
            )
        if event:
            ready = []
            (actions, openings) = (
                list(self.model.pending_actions),
                list(self._grippers()),
            )
            for edge in edges:
                onset = closing_phase_evidence(edge, actions, openings)
                for phase, offset in (
                    ("narrowing", onset["narrowing_action_offset"]),
                    ("closure", edge["action_offset"]),
                ):
                    if phase == "narrowing" and edge["action_offset"] == 0:
                        continue
                    key = (*edge["key"], phase)
                    if offset == 0 and key not in self._approved_actuation_phases:
                        ready.append(dict(onset, phase=phase, phase_key=list(key)))
            event["evidence"]["closures"] = ready
        return event

    def _fresh_pre_action_event(self):
        event = super()._fresh_pre_action_event()
        if event:
            return event
        if (
            self._observation_due_step is not None
            and int(self.task.take_action_cnt) >= self._observation_due_step
        ):
            return dict(
                type="MODEL_SELECTED_OBSERVATION_REVIEW",
                layer="ACTION",
                blocking=True,
                evidence=dict(
                    source="GPT requested actual SYSTEM0 execution feedback",
                    requested_observation_step=self._observation_due_step,
                ),
            )
        return None

    def run_until_event(self, *, request_id, reason, steps=None):
        if request_id != self.request_id:
            raise ValueError("Stale GPT response request_id")
        if self.owner != "system0":
            raise ValueError("SYSTEM0 execution prohibited while GPT owns the subtask")
        if steps is not None and (
            type(steps) is not int
            or not 1 <= steps <= int(self.packet["remaining_steps"])
        ):
            raise ValueError(
                "Optional SYSTEM0 observation steps must be a positive integer within remaining_steps"
            )
        self._observation_due_step = (
            None if steps is None else int(self.task.take_action_cnt) + steps
        )
        return super().run_until_event(request_id=request_id, reason=reason)

    def start_takeover(self, **kwargs):
        result = super().start_takeover(**kwargs)
        self._observation_due_step = None
        return result

    def publish(self, reason):
        packet = super().publish(reason)
        packet["protocol"] = "event-and-model-observation/exclusive-direct.v3"
        packet["direct_control_contract"].update(
            grasp_event="grasp-bearing chunk approach, meaningful narrowing and closing crossing",
            keep_system0_steps="optional model-selected positive length; earlier events still stop execution",
        )
        self.packet = packet
        self._rewrite_packet(packet)
        return packet

    def setup(self):
        packet = super().setup()
        path = self.output / "combined_manifest.json"
        manifest = json.loads(path.read_text())
        manifest.update(
            approach_direct=True,
            model_selected_system0_observation_steps=True,
            gripper_review="early approach, narrowing/crossing and opening feedback",
        )
        write_json(path, manifest)
        return packet
