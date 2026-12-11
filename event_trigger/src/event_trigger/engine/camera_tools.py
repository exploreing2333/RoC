import hashlib
import json
import sys
from pathlib import Path
from event_trigger.engine.unified_tools import UnifiedEpisodeTools, adapter
from event_trigger.engine.direct_input import pose_specs
from event_trigger.engine.camera_input import observation


class CameraEpisodeTools(UnifiedEpisodeTools):
    def _packet(self, reply):
        packet = observation(super()._packet(reply))
        if packet.get("rollout_finished"):
            return packet
        self.request = packet
        adapter.write_json(self.observation_path, packet)
        adapter.write_json(self.output / "latest.json", packet)
        receipt = dict(
            request_id=packet["request_id"],
            step_id=packet["step_id"],
            owner=packet.get("owner"),
            keys=sorted(packet),
            observation_path=str(self.observation_path),
            observation_sha256=hashlib.sha256(
                self.observation_path.read_bytes()
            ).hexdigest(),
            images=[
                dict(
                    camera=item["camera"],
                    path=item["path"],
                    sha256=hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest(),
                )
                for item in packet["images"]
            ],
        )
        with (self.output / "original_wrist_input_delivery.jsonl").open("a") as stream:
            stream.write(json.dumps(receipt) + "\n")
        return packet


def main():
    if "--direct-role-file" in sys.argv or "--hybrid-direct" not in sys.argv:
        raise ValueError(
            "Original wrist direct requires one unified hybrid conversation"
        )
    original = adapter.tool_specs
    adapter.tool_specs = lambda *a, **kw: pose_specs(original(*a, **kw))
    adapter.EpisodeTools = CameraEpisodeTools
    adapter.main()


if __name__ == "__main__":
    main()
