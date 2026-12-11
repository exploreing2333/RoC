"""Identity-only index of published same-episode PNGs, never object analysis."""

import hashlib
import json
from pathlib import Path


class EpisodeImages:
    def __init__(self, episode):
        self.episode = Path(episode)
        self.observations = {}
        self.hashes = {}

    def snapshot(self):
        latest = self.episode / "latest.json"
        if not latest.is_file():
            return {}, None
        current = json.loads(latest.read_text())
        cutoff = current.get("step_id")
        if type(cutoff) is not int:
            return {}, None
        for path in (self.episode / "observations").glob("*/observation.json"):
            stamp = path.stat().st_mtime_ns
            if self.observations.get(path, (None,))[0] != stamp:
                self.observations[path] = (stamp, json.loads(path.read_text()))
        packets = [
            v[1]
            for v in self.observations.values()
            if v[1].get("step_id", cutoff + 1) <= cutoff
        ]
        packets.sort(key=lambda p: p["step_id"])
        packets.append(current)
        mapping = {}
        identities = {}
        current_hashes = []
        for packet in packets:
            for item in packet.get("images", []):
                source = Path(item["path"])
                if not source.resolve().is_relative_to(self.episode.parent.resolve()):
                    raise ValueError("Published image escaped this episode")
                stamp = (source.stat().st_mtime_ns, source.stat().st_size)
                if self.hashes.get(source, (None,))[0] != stamp:
                    self.hashes[source] = (
                        stamp,
                        hashlib.sha256(source.read_bytes()).hexdigest(),
                    )
                descriptor = dict(item)
                camera = item.get("source_camera", item.get("camera"))
                descriptor["step_id"] = (
                    item.get("step_id", packet["step_id"])
                    if camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                    else None
                )
                digest = self.hashes[source][1]
                identity = (descriptor["step_id"], camera)
                identities.setdefault(digest, set()).add(identity)
                # Identical pixels can occur at different ACKs. Do not invent
                # an ACK identity for a native tool image without its path.
                mapping[digest] = descriptor if len(identities[digest]) == 1 else None
                if packet is current:
                    current_hashes.append(digest)
        current["_sampling_image_hashes"] = current_hashes
        return mapping, current
