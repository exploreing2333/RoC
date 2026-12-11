import pytest
import torch

from monitor.trainers.subtask_rbm_trainer import (
    distributed_task_weighted_mean,
    late_keep_calibration_scale,
)


def test_late_keep_selects_only_noninitial_keep_rows_in_closed_interval():
    progress = torch.tensor(
        [
            [0.0, 0.70],
            [0.0, 0.80],
            [0.0, 0.90],
            [0.0, 0.80],
            [0.0, 0.80],
            [0.0, 0.95],
        ]
    )
    mask = torch.ones_like(progress)
    done = torch.tensor([False, False, False, True, False, False])
    roles = torch.tensor([57, 59, 62, 58, 56, 57])
    scale, selected = late_keep_calibration_scale(
        progress, mask, done, roles, 1.25, 0.70, 0.90
    )
    assert selected.tolist() == [True, True, True, False, False, False]
    assert scale.tolist() == pytest.approx([1.25, 1.25, 1.25, 1.0, 1.0, 1.0])


def test_late_keep_factor_preserves_equal_task_contribution():
    values = torch.tensor([1.0, 3.0, 10.0, 20.0])
    base = torch.ones(4)
    factor = torch.tensor([1.25, 1.0, 1.25, 1.0])
    task_ids = torch.tensor([0, 0, 1, 1])
    result = distributed_task_weighted_mean(values, base * factor, task_ids, 2)
    expected = ((1.25 * 1.0 + 3.0) / 2.25 + (1.25 * 10.0 + 20.0) / 2.25) / 2
    assert result.item() == pytest.approx(expected)


@pytest.mark.parametrize("multiplier", [0.0, 0.99])
def test_late_keep_rejects_downweighting(multiplier):
    with pytest.raises(ValueError, match="at least 1"):
        late_keep_calibration_scale(
            torch.tensor([[0.8]]),
            torch.tensor([[1.0]]),
            torch.tensor([False]),
            torch.tensor([57]),
            multiplier,
            0.7,
            0.9,
        )
