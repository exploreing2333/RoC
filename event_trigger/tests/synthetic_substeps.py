"""Build synthetic historical archives for read-only evidence regression tests."""

import hashlib
import io
import json
from pathlib import Path
import zipfile
from PIL import Image

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class ArchiveFixture:
    def __init__(self, output, episode_id, ack, timestep, capture):
        self.root = Path(output) / "substep_rgb"
        self.episode_id, self.ack = episode_id, ack
        self.timestep, self.capture = timestep, capture
        self.frames, self.images = [], {}

    def tick(self, tick):
        frame = dict(physics_step=tick, cameras=[])
        for camera, rgb in self.capture().items():
            image = Image.fromarray(rgb).convert("RGB")
            data = io.BytesIO()
            image.save(data, format="PNG")
            entry = f"{tick:09d}/{camera}.png"
            self.images[entry] = data.getvalue()
            frame["cameras"].append(
                dict(
                    camera=camera,
                    entry=entry,
                    width=image.width,
                    height=image.height,
                    sha256=hashlib.sha256(data.getvalue()).hexdigest(),
                )
            )
        self.frames.append(frame)

    def finish_ack(self):
        self.root.mkdir(parents=True, exist_ok=True)
        ack = self.ack()
        with zipfile.ZipFile(self.root / f"ack_{ack:06d}.zip", "w") as archive:
            for name, payload in self.images.items():
                archive.writestr(name, payload)
            archive.writestr(
                "index.json",
                json.dumps(
                    dict(
                        protocol="actual_substep_rgb_v1",
                        episode_id=self.episode_id,
                        ack=ack,
                        timestep_s=self.timestep,
                        complete=True,
                        frames=self.frames,
                        rendering="synthetic historical RGB",
                        capture_phase="after_actual_scene_step_before_task_scoring",
                    )
                ),
            )
        (self.root / "status.json").write_text(
            json.dumps(dict(recording=False, last_published_ack=ack))
        )
