"""Portable JSONL supervision with caller-provided RGB paths and labels."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from monitor.data.dataset_types import ProgressSample


def c51_targets(values, bins=10):
    """Project continuous [0, 1] progress onto adjacent, equally spaced bins."""
    x = torch.as_tensor(values, dtype=torch.float32)
    if (
        bins < 2
        or x.ndim != 1
        or not torch.isfinite(x).all()
        or torch.any((x < 0) | (x > 1))
    ):
        raise ValueError(
            "Expected finite progress values in [0, 1] and at least two bins"
        )
    position = x * (bins - 1)
    lower = position.floor().long()
    upper = position.ceil().long()
    fraction = position - lower
    targets = torch.zeros(len(x), bins)
    targets.scatter_add_(1, lower[:, None], (1 - fraction)[:, None])
    targets.scatter_add_(1, upper[:, None], fraction[:, None])
    return targets


class ProgressDataset(Dataset):
    """Read prepared temporal samples; labels and boundaries remain caller-owned."""

    def __init__(self, manifest, bins=10):
        self.manifest = Path(manifest).expanduser().resolve()
        self.bins = bins
        self.rows = [
            json.loads(line)
            for line in self.manifest.read_text().splitlines()
            if line.strip()
        ]
        if not self.rows:
            raise ValueError("The monitor dataset is empty")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        value = json.loads(json.dumps(self.rows[index]))
        trajectory = value["trajectory"]
        paths = trajectory.pop("frame_paths")
        if not paths:
            raise ValueError("Each sample requires RGB frames")
        frames = []
        for path in paths:
            with Image.open(self.manifest.parent / path) as image:
                frames.append(np.asarray(image.convert("RGB")))
        frames = np.stack(frames)
        target = torch.as_tensor(trajectory["target_progress"], dtype=torch.float32)
        if target.ndim == 1:
            target = c51_targets(target, self.bins)
        if (
            target.ndim != 2
            or target.shape[-1] != self.bins
            or not torch.isfinite(target).all()
            or torch.any(target < 0)
        ):
            raise ValueError("Invalid C51 targets")
        if not torch.allclose(target.sum(-1), torch.ones(len(target)), atol=1e-4):
            raise ValueError("C51 rows must sum to one")
        trajectory.update(
            frames=frames, frames_shape=frames.shape, target_progress=target
        )
        value.setdefault("planner_protocol", "cortex_progress_planner")
        value.setdefault("causal_language_schema", "current_subtask_memory_update")
        if value["planner_protocol"] != "cortex_progress_planner":
            raise ValueError("Only the event-gated progress protocol is supported")
        return ProgressSample(**value)
