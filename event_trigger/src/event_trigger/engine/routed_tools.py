import importlib.util
import json
import shutil
import sys
from pathlib import Path
from event_trigger.engine.camera_tools import CameraEpisodeTools, adapter
from event_trigger.engine import policy_context
from event_trigger.engine.skill_routing import route


class RoutedEpisodeTools(CameraEpisodeTools):
    def _publish(self, packet):
        return self._route_publish(packet)

    def _write_packet(self, packet):
        self.request = packet
        adapter.write_json(self.observation_path, packet)
        adapter.write_json(self.output / "latest.json", packet)
        return packet

    def _route_publish(self, packet):
        if packet.get("rollout_finished"):
            return self._write_packet(packet)
        agent = self.output.parent / "agent"
        base = {
            k: v for (k, v) in packet.items() if k not in ("skill_route", "input_guide")
        }
        adapter.write_json(self.observation_path, base)
        index = agent / "scratch/inputs" / base["request_id"] / "current.json"
        helper = (
            agent / "context/skills/robot-hybrid-router/scripts/pack_observation.py"
        )
        if not hasattr(self, "_input_packer"):
            spec = importlib.util.spec_from_file_location(
                "current_episode_input_packer", helper
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._input_packer = module
        self._input_packer.normalize(self.observation_path, index)
        delivered = getattr(self, "_delivered_skills", set())
        (result, receipt) = route(
            base,
            agent,
            getattr(self, "_skill_stage", None),
            index,
            delivered_skills=delivered,
        )
        published = self._write_packet(result)
        self._skill_stage = receipt["stage"]
        self._delivered_skills = delivered | {receipt["skill"]}
        with (self.output / "skill_routing.jsonl").open("a") as stream:
            stream.write(json.dumps(receipt) + "\n")
        return published


def main():
    original_prepare = policy_context.prepare

    def prepare(role_file, skill_root):
        receipts = original_prepare(role_file, skill_root)
        source = Path(role_file).parent / "context/skills"
        destination = Path(skill_root) / "context/skills"
        if not source.is_dir():
            raise ValueError("Selected skill set is missing phase skills")
        shutil.copytree(source, destination)
        import hashlib

        for path in sorted(source.rglob("*")):
            if path.is_file():
                receipts.append(
                    dict(
                        file="skills/" + str(path.relative_to(source)),
                        source=str(path.resolve()),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
        return receipts

    policy_context.prepare = prepare
    adapter.EpisodeTools = RoutedEpisodeTools
    adapter.main()


if __name__ == "__main__":
    main()
