from __future__ import annotations
import json
from event_trigger.engine.approach_phase import ApproachDirectSession
from event_trigger.engine.combined_session import write_json
from event_trigger.engine.event_supervisor import ThreeEventDirectSession


class ReleaseDirectSession(ApproachDirectSession):
    def _operation_event(self):
        if self.owner != "system0":
            return None
        feedback = self._release_feedback_event()
        if feedback:
            return feedback
        grasp = ThreeEventDirectSession._operation_event(self)
        if grasp:
            return grasp
        return self._pre_release_event()

    def publish(self, reason):
        packet = super().publish(reason)
        packet["protocol"] = "original-grasp-and-release/exclusive-direct.v1"
        packet["direct_control_contract"].update(
            grasp_event="original whole-chunk new-closure review",
            release_event="before meaningful opening and actual-command phase feedback",
            release_completion="infer support and clearance from actual RGB; command phase is not proof",
        )
        self.packet = packet
        self._rewrite_packet(packet)
        return packet

    def setup(self):
        packet = super().setup()
        path = self.output / "combined_manifest.json"
        manifest = json.loads(path.read_text())
        manifest.update(
            approach_direct=False,
            release_direct=True,
            gripper_review="original full-chunk closure plus opening onset/feedback",
        )
        write_json(path, manifest)
        return packet
