import sys
from pathlib import Path
from event_trigger.engine import episode_tools as adapter
from event_trigger.engine.direct_input import direct_packet, native_response, pose_specs


class UnifiedEpisodeTools(adapter.EpisodeTools):
    def _packet(self, reply):
        packet = super()._packet(reply)
        if packet.get("rollout_finished"):
            return packet
        packet = direct_packet(packet)
        self.request = packet
        adapter.write_json(self.observation_path, packet)
        adapter.write_json(self.output / "latest.json", packet)
        return packet

    def act(self, observation_path, response=None, **kwargs):
        converted = (
            response if self.session.owner == "system0" else native_response(response)
        )
        return super().act(observation_path, converted, **kwargs)


def main():
    if "--direct-role-file" in sys.argv:
        raise ValueError("Unified direct uses one persistent thread and one NOTES")
    if "--hybrid-direct" not in sys.argv:
        raise ValueError("Unified direct requires the three-event hybrid contract")
    original_specs = adapter.tool_specs
    adapter.tool_specs = lambda *a, **kw: pose_specs(original_specs(*a, **kw))
    adapter.EpisodeTools = UnifiedEpisodeTools
    adapter.main()


if __name__ == "__main__":
    main()
