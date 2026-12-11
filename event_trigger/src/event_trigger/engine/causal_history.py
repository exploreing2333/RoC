from __future__ import annotations
import numpy as np
from event_trigger.history_io import append_record
from event_trigger.engine.combined_session import write_json
from event_trigger.engine.successor_transactions import System05SuccessorDirectSession


class ContactHistoryDirectSession(System05SuccessorDirectSession):
    def __init__(self, *args, **kwargs):
        self._direct_steps = []
        self._direct_history_dirty = False
        self._direct_steps_delivered = 0
        self._direct_before_snapshot = None
        super().__init__(*args, **kwargs)

    @property
    def direct_manifest(self):
        return self.output / "direct_experience" / "manifest.json"

    def run_gpt_eef(self, response):
        self._direct_before_snapshot = self._system0_observation_snapshot()
        try:
            return super().run_gpt_eef(response)
        finally:
            self._direct_before_snapshot = None

    def _append_native_row(self, row):
        super()._append_native_row(row)
        if row.get("source") != "GPT_ACTION":
            return
        before = self._direct_before_snapshot
        after = self._system0_observation_snapshot()
        step = int(row["step_id"])
        if (
            before is None
            or int(before["step_id"]) != step - 1
            or int(after["step_id"]) != step
        ):
            raise RuntimeError(
                "Direct RGB history must match actual consecutive native ACKs"
            )
        directory = self.direct_manifest.parent / "transitions" / f"step_{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        pairs = {"before_images": [], "after_images": []}
        for phase, snapshot in (("before", before), ("after", after)):
            for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
                path = directory / f"{phase}_{camera}.png"
                self._save_rgb(path, snapshot["images"][camera])
                pairs[f"{phase}_images"].append(dict(camera=camera, path=str(path)))
        entry = dict(
            transition_id=f"direct_transition_{step - 1:06d}_{step:06d}",
            before_step_id=step - 1,
            after_step_id=step,
            executed_action=np.asarray(row["action"]).tolist(),
            target=row["target"],
            controller_status=row["controller_status"],
            before_eef=before["current_eef"],
            after_eef=after["current_eef"],
            measured_eef_motion=self._eef_motion(
                before["current_eef"], after["current_eef"]
            ),
            physics_substeps=int(row["physics_substeps"]),
            simulation_duration_s=int(row["physics_substeps"])
            * float(self.task.scene.get_timestep()),
            **pairs,
        )
        self._direct_steps.append(entry)
        self._direct_before_snapshot = after
        self._direct_history_dirty = True
        append_record(self.direct_manifest.parent / "transitions.jsonl", entry)

    def _flush_history(self):
        if self._direct_history_dirty:
            write_json(
                self.direct_manifest,
                dict(
                    schema="gpt_direct.same_episode_native_action_rgb.v1",
                    current_episode_only=True,
                    object_ground_truth_used=False,
                    reward_used=False,
                    outcome_labels_used=False,
                    coverage="every actually executed GPT EEF native ACK; exact joint return retains existing segment feedback",
                    ordering="strict execution order",
                    selection="none",
                    transitions=self._direct_steps,
                ),
            )
            self._direct_history_dirty = False
        super()._flush_history()

    def publish(self, reason):
        packet = super().publish(reason)
        start = self._direct_steps_delivered
        delta = self._direct_steps[start:]
        history_images = []
        for entry in delta:
            if entry["after_step_id"] == packet["step_id"]:
                continue
            for item in entry["after_images"]:
                history_images.append(
                    dict(
                        camera=f"policy_direct_step_{entry['after_step_id']:06d}_{item['camera']}",
                        source_camera=item["camera"],
                        path=item["path"],
                        role="same_episode_direct_post_action_observation",
                        transition_id=entry["transition_id"],
                        after_step_id=entry["after_step_id"],
                    )
                )
        prior = [item for item in packet["images"] if item.get("source_camera")]
        current = [item for item in packet["images"] if not item.get("source_camera")]
        packet["images"] = (
            sorted(prior + history_images, key=lambda i: i["after_step_id"]) + current
        )
        packet["same_episode_direct_experience"] = dict(
            manifest_path=str(self.direct_manifest),
            transition_count=len(self._direct_steps),
            delivered_before_this_packet=start,
            delivered_after_this_packet=len(self._direct_steps),
            delta_sequence=delta,
            current_episode_only=True,
            object_ground_truth_used=False,
            reward_used=False,
            outcome_labels_used=False,
            selection="none",
            interpretation="Raw actual actions, robot ACK and chronological RGB; intermediate images are past evidence, final three RGB are current. No object-motion or success labels.",
        )
        steps = self.segments[-1].get("steps", []) if self.segments else []
        dt = float(self.task.scene.get_timestep())
        timings = [
            dict(
                step_id=r["step_id"],
                source=r["source"],
                physics_substeps=int(r["physics_substeps"]),
                simulation_duration_s=int(r["physics_substeps"]) * dt,
            )
            for r in steps
        ]
        packet["native_execution_timing"] = dict(
            source="actual executed robot native ACKs and physics clock only",
            timestep_s=dt,
            recent_segment_calls=timings,
            recent_segment_duration_s=sum(
                (t["simulation_duration_s"] for t in timings)
            ),
            native_call_is_not_one_physics_tick=True,
        )
        if packet.get("combined_policy_history") is not None:
            packet["combined_policy_history"].update(
                direct_manifest_path=str(self.direct_manifest),
                direct_native_transitions_total=len(self._direct_steps),
                current_direct_delta=[d["transition_id"] for d in delta],
            )
        self.packet = packet
        self._rewrite_packet(packet)
        self._direct_steps_delivered = len(self._direct_steps)
        return packet

    @staticmethod
    def _history_observation(packet):
        result = System05SuccessorDirectSession._history_observation(packet)
        result["same_episode_direct_experience"] = packet.get(
            "same_episode_direct_experience"
        )
        result["native_execution_timing"] = packet.get("native_execution_timing")
        return result

    def setup(self):
        packet = super().setup()
        import json

        path = self.output / "combined_manifest.json"
        data = json.loads(path.read_text())
        data.update(
            direct_step_history=True,
            direct_history_input="native RGB/own robot actions/ACK and physics clock",
        )
        write_json(path, data)
        return packet

    def _finish(self, reason, *, early_stop=False):
        result = super()._finish(reason, early_stop=early_stop)
        result.update(
            direct_step_history=True,
            direct_native_history_steps=len(self._direct_steps),
        )
        write_json(self.output / "result.json", result)
        return result
