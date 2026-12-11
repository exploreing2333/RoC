"""Prepared policy samples and causal memory indices."""

import json
from pathlib import Path
import torch
from torch.utils.data import Dataset

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def memory_indices(frame, subtask_start, offset=8):
    if not 0 <= subtask_start <= frame or offset <= 0:
        raise ValueError("Invalid causal memory boundary")
    recent = frame - offset
    return (0, recent if recent >= subtask_start else -1), (
        True,
        recent >= subtask_start,
    )


class PreparedDataset(Dataset):
    """Load preprocessed samples listed by a portable JSON manifest.

    Each sample is a tensor-only torch file with the fields accepted by
    Policy.build_inputs. No task identifiers or label-rewriting rules are used.
    """

    def __init__(self, manifest, **kwargs):
        self.manifest = Path(manifest).expanduser().resolve()
        data = json.loads(self.manifest.read_text())
        if data.get("format") != "roc.policy.samples.v1" or not data.get("samples"):
            raise ValueError("Expected a nonempty roc.policy.samples.v1 manifest")
        self.samples = [
            (self.manifest.parent / row).resolve() for row in data["samples"]
        ]
        if any(not path.is_file() for path in self.samples):
            raise FileNotFoundError("A prepared policy sample is missing")
        self.episode_indices = list(range(len(self.samples)))
        self.event_anchor_batch_grouping = False

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        value = torch.load(self.samples[index], map_location="cpu", weights_only=True)
        return validate_sample(value)


def validate_sample(value):
    """Validate the selected policy's unbatched tensor and causal-memory contract."""
    required = {
        "video",
        "action",
        "proprio",
        "context",
        "context_mask",
        "frame_index",
        "memory_subtask_start",
        "event_anchor_latents",
        "event_anchor_frame_indices",
        "event_anchor_valid_mask",
        "event_anchor_group_id",
    }
    if not isinstance(value, dict) or required - value.keys():
        raise ValueError(
            f"Missing prepared sample fields: {sorted(required - value.keys()) if isinstance(value, dict) else sorted(required)}"
        )
    if any(not torch.is_tensor(tensor) for tensor in value.values()):
        raise ValueError("Prepared samples contain tensors only")
    if any(
        tensor.is_floating_point() and not torch.isfinite(tensor).all()
        for tensor in value.values()
    ):
        raise ValueError("Prepared samples must contain finite tensors")
    video, action, context = value["video"], value["action"], value["context"]
    if (
        video.ndim != 4
        or video.shape[:2] != (3, 9)
        or any(size % 16 for size in video.shape[-2:])
    ):
        raise ValueError("Expected video [3, 9, H, W] with spatial multiples of 16")
    if (
        action.shape != (32, 14)
        or value["proprio"].ndim != 2
        or value["proprio"].shape[-1] != 14
    ):
        raise ValueError("Expected action [32, 14] and proprio [T, 14]")
    mask = value["context_mask"]
    if (
        context.ndim != 2
        or context.shape[-1] != 4096
        or mask.shape != context.shape[:1]
        or not mask.bool().any()
    ):
        raise ValueError("Expected nonempty T5 context [L, 4096] and aligned mask")
    for key in ("frame_index", "memory_subtask_start", "event_anchor_group_id"):
        if value[key].ndim != 0 or value[key].is_floating_point():
            raise ValueError(f"{key} must be an integer scalar tensor")
    indices, valid = memory_indices(
        int(value["frame_index"]), int(value["memory_subtask_start"])
    )
    if value["event_anchor_frame_indices"].tolist() != list(indices) or value[
        "event_anchor_valid_mask"
    ].tolist() != list(valid):
        raise ValueError(
            "Memory indices must be frame zero and causal same-subtask t-8"
        )
    anchors = value["event_anchor_latents"]
    if anchors.ndim != 4 or anchors.shape[1] != 2:
        raise ValueError("Expected independent memory latents [C, 2, h, w]")
    return value
