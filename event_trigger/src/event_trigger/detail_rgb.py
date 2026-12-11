"""Optional actual ACK-detail RGB. Never step, score, or replace model images."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

from PIL import Image

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class DetailRGB:
    def __init__(self, output, episode_id, capture):
        self.root = Path(output) / "actor_rgb"
        self.episode_id, self.capture = episode_id, capture
        self.error = None
        self.seconds = 0.0
        self.frames = 0
        self.last_ack = None

    def record(self, ack, physics_step):
        if self.error is not None or ack == self.last_ack:
            return
        start = perf_counter()
        try:
            folder = self.root / f"ack_{ack:06d}"
            if (folder / "index.json").exists():
                return  # One immutable representation of an actual observation.
            rgb = self.capture()
            folder.mkdir(parents=True, exist_ok=True)
            images = []
            for camera in CAMERAS:
                im = Image.fromarray(rgb[camera]).convert("RGB")
                path = folder / (camera + ".png")
                im.save(path, compress_level=1)
                images.append(
                    dict(
                        camera=camera,
                        path=str(path),
                        width=im.width,
                        height=im.height,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
            index = dict(
                protocol="actual_detail_rgb_v1",
                episode_id=self.episode_id,
                ack=ack,
                physics_step=physics_step,
                complete=True,
                stream="detail",
                rendering="native_raster_rgb",
                capture_phase="actual_ack_observation",
                cameras=images,
            )
            pending = folder / "index.pending"
            pending.write_text(json.dumps(index, separators=(",", ":")))
            pending.replace(folder / "index.json")
            self.frames += 1
            self.last_ack = ack
        except Exception as error:
            self.error = dict(type=type(error).__name__, message=str(error))
        finally:
            self.seconds += perf_counter() - start
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                path = self.root / "status.pending"
                path.write_text(
                    json.dumps(
                        dict(
                            recording=self.error is None,
                            error=self.error,
                            recorded_observations=self.frames,
                            capture_seconds=self.seconds,
                            cadence="actual ACK observations only",
                        )
                    )
                )
                path.replace(self.root / "status.json")
            except OSError:
                pass  # Optional recording cannot interrupt native execution.
