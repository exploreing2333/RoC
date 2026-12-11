import json
import pytest
import torch
from policy.data import PreparedDataset, memory_indices, validate_sample
from policy.multiview import compose_three_camera_rgb, split_three_camera_rgb
from policy.models.wan22.helpers.io import ModelConfig


def sample():
    return dict(
        video=torch.zeros(3, 9, 16, 16),
        action=torch.zeros(32, 14),
        proprio=torch.zeros(1, 14),
        context=torch.zeros(4, 4096),
        context_mask=torch.ones(4, dtype=torch.bool),
        frame_index=torch.tensor(12),
        memory_subtask_start=torch.tensor(8),
        event_anchor_latents=torch.zeros(4, 2, 2, 2),
        event_anchor_frame_indices=torch.tensor([0, -1]),
        event_anchor_valid_mask=torch.tensor([True, False]),
        event_anchor_group_id=torch.tensor(1),
    )


def test_prepared_samples_load_without_source_dataset(tmp_path):
    torch.save(sample(), tmp_path / "sample.pt")
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"format": "roc.policy.samples.v1", "samples": ["sample.pt"]})
    )
    dataset = PreparedDataset(path)
    assert len(dataset) == 1 and dataset[0]["action"].shape == (32, 14)


def test_prepared_samples_reject_cross_boundary_memory():
    value = sample()
    value["event_anchor_frame_indices"] = torch.tensor([0, 4])
    value["event_anchor_valid_mask"] = torch.tensor([True, True])
    with pytest.raises(ValueError, match="same-subtask"):
        validate_sample(value)
    with pytest.raises(ValueError):
        memory_indices(4, 8)


def test_rgb_mosaic_matches_online_high_then_wrists():
    views = {
        "cam_high": torch.full((1, 3, 256, 320), 1.0),
        "cam_left_wrist": torch.full((1, 3, 128, 160), 2.0),
        "cam_right_wrist": torch.full((1, 3, 128, 160), 3.0),
    }
    mosaic = compose_three_camera_rgb(views)
    assert mosaic.shape == (1, 3, 384, 320) and mosaic[..., :256, :].eq(1).all()
    for actual, expected in zip(split_three_camera_rgb(mosaic), views.values()):
        torch.testing.assert_close(actual, expected)


def test_missing_assets_never_become_empty_checkpoint_lists(tmp_path, monkeypatch):
    monkeypatch.setenv("POLICY_MODEL_ROOT", str(tmp_path))
    cfg = ModelConfig(
        model_id="external", origin_file_pattern="*.safetensors", skip_download=True
    )
    with pytest.raises(FileNotFoundError, match="asset not found"):
        cfg.download_if_necessary()
    explicit = ModelConfig(path=str(tmp_path / "missing.pt"))
    with pytest.raises(FileNotFoundError):
        explicit.download_if_necessary()
