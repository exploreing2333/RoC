"""Joint C51 progress, event-gate and subtask-language objective."""

from __future__ import annotations
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import Trainer
from monitor.models.utils import convert_discrete_target_to_continuous
from monitor.utils.logger import get_logger

logger = get_logger()


def distributed_task_weighted_mean(values, weights, task_ids, num_tasks):
    """Mean of per-task weighted losses across the effective DDP batch.

    Inverse pair weights are normalized within each task, so task length and
    duplicated-pair frequency cannot increase its contribution to an objective.
    """
    if values.shape != weights.shape or task_ids.shape != values.shape[:1]:
        raise ValueError(
            "Task-weighted loss requires aligned values, weights and row task ids"
        )
    if torch.any(task_ids.lt(0)) or torch.any(task_ids.ge(num_tasks)):
        raise ValueError("Task ids are outside the balanced training task set")
    if not torch.isfinite(weights).all() or torch.any(weights.lt(0)):
        raise ValueError("Task loss weights must be finite and nonnegative")
    ids = (
        task_ids.to(values.device)
        .reshape((-1,) + (1,) * (values.ndim - 1))
        .expand_as(values)
        .reshape(-1)
    )
    w = weights.to(values.device, torch.float32).reshape(-1)
    denominators = w.new_zeros(num_tasks).scatter_add_(0, ids, w.detach())
    numerators = w.new_zeros(num_tasks).scatter_add_(
        0, ids, values.float().reshape(-1) * w
    )
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        dist.all_reduce(denominators, op=dist.ReduceOp.SUM)
    present = denominators.gt(0)
    return (
        float(world_size)
        * (numerators / denominators.clamp_min(1e-12))[present].sum()
        / present.sum().clamp_min(1)
    )


def late_keep_calibration_scale(
    local_progress,
    progress_mask,
    target_done,
    role_ids,
    multiplier,
    progress_min,
    progress_max,
):
    """Upweight genuine late-subtask KEEP rows without changing their labels.

    The returned row scale is normalized by the caller's task-weighted mean,
    so the intervention changes only the relative late-KEEP emphasis inside
    each task and cannot increase one task's contribution to the objective.
    """
    if local_progress.ndim != 2 or progress_mask.shape != local_progress.shape:
        raise ValueError(
            "Late-KEEP calibration requires aligned [batch, time] progress tensors"
        )
    if (
        target_done.shape != local_progress.shape[:1]
        or role_ids.shape != target_done.shape
    ):
        raise ValueError(
            "Late-KEEP calibration requires one done target and role id per row"
        )
    multiplier = float(multiplier)
    progress_min = float(progress_min)
    progress_max = float(progress_max)
    if multiplier < 1.0:
        raise ValueError("Late-KEEP calibration multiplier must be at least 1")
    if not 0.0 <= progress_min <= progress_max <= 1.0:
        raise ValueError("Late-KEEP calibration progress range must lie inside [0, 1]")
    initial = role_ids.eq(56) | role_ids.eq(67)
    current_progress = local_progress[:, -1]
    selected = (
        progress_mask[:, -1].bool()
        & ~target_done.bool()
        & ~initial
        & current_progress.ge(progress_min)
        & current_progress.le(progress_max)
    )
    scale = torch.ones_like(current_progress, dtype=torch.float32)
    scale = torch.where(selected, scale.new_full((), multiplier), scale)
    return (scale, selected)


def compute_distributed_target_fraction_weights(
    base_weights: torch.Tensor,
    positive_mask: torch.BoolTensor,
    negative_mask: torch.BoolTensor,
    target_positive_fraction: float,
) -> dict[str, torch.Tensor]:
    """Reweight one binary subset to a requested effective DDP mass fraction."""
    if not 0.0 < target_positive_fraction < 1.0:
        raise ValueError(
            "Target positive fraction must lie strictly between zero and one"
        )
    if (
        base_weights.ndim != 1
        or positive_mask.shape != base_weights.shape
        or negative_mask.shape != base_weights.shape
    ):
        raise ValueError(
            "Target-fraction weights require aligned one-dimensional tensors"
        )
    if torch.any(positive_mask & negative_mask):
        raise ValueError("Positive and negative target-fraction masks must be disjoint")
    weights = base_weights.float().clone()
    counts = torch.stack([weights[positive_mask].sum(), weights[negative_mask].sum()])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    (positive_mass, negative_mass) = counts.unbind()
    if positive_mass.item() <= 0.0 or negative_mass.item() <= 0.0:
        positive_scale = weights.new_tensor(1.0)
    else:
        odds = target_positive_fraction / (1.0 - target_positive_fraction)
        positive_scale = (odds * negative_mass / positive_mass).detach()
        weights[positive_mask] *= positive_scale
    return {
        "weights": weights.to(dtype=base_weights.dtype),
        "positive_scale": positive_scale,
        "positive_mass": positive_mass.detach(),
        "negative_mass": negative_mass.detach(),
    }


class SubtaskRBMTrainer(Trainer):
    """C51 progress, binary event gating and event-conditioned JSON supervision.

    Role IDs describe temporal positions, not task identities. Language loss is
    active at initialization, internal completion and terminal completion.
    """

    def __init__(self, *args, config, **kwargs):
        self.config = config
        self.last_objectives = {}
        super().__init__(*args, **kwargs)

    def _mean(self, values, weights, batch):
        if values.shape != weights.shape:
            raise ValueError("Loss values and weights must have identical shapes")
        if getattr(self.config.data, "balanced_groups", False):
            return distributed_task_weighted_mean(
                values, weights, batch["cortex_task_id"], self.config.data.num_groups
            )
        if not torch.isfinite(weights).all() or torch.any(weights < 0):
            raise ValueError("Loss weights must be finite and nonnegative")
        denominator = weights.detach().sum()
        world_size = 1
        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
        # A microbatch may contain only initialization, with no gate targets.
        return world_size * (values * weights).sum() / denominator.clamp_min(1e-12)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        batch = inputs.get("progress_inputs", {})
        if not batch or inputs.get("num_progress", 0) <= 0:
            raise ValueError("Expected nonempty progress/subtask examples")
        protocol = batch.get("planner_protocol_id")
        if protocol is None or not torch.all(protocol.eq(6)):
            raise ValueError("The monitor trainer requires the event-gated protocol")
        keys = (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
            "labels",
            "planner_protocol_id",
            "instruction_context_mask",
            "compact_done_token_mask",
            "completed_history_attention_token_mask",
            "observation_attention_token_mask",
        )
        outputs = model(
            **{key: batch[key] for key in keys if key in batch}, sample_type="progress"
        )
        cfg = self.config.loss
        logits = outputs.progress_logits.float()
        target = batch["target_progress"].to(logits)
        if (
            target.shape != logits.shape
            or logits.shape[-1] != cfg.progress_discrete_bins
        ):
            raise ValueError("C51 targets must match [batch, time, bins] logits")
        valid = (
            batch["padding_mask"]
            * batch["target_progress_mask"].unsqueeze(-1)
            * batch["predict_last_frame_mask"]
        ).to(logits)
        if not torch.allclose(
            target.sum(-1)[valid.bool()],
            torch.ones_like(valid[valid.bool()]),
            atol=1e-4,
        ):
            raise ValueError("Each valid C51 target must sum to one")
        roles = batch["sample_role_id"].to(logits.device)
        done = batch["target_done"].to(logits.device).bool()
        terminal = batch["target_task_done"].to(logits.device).bool()
        initial = roles.eq(56) | roles.eq(67)
        internal = roles.eq(58) | roles.eq(63) | roles.eq(69)
        completion = internal | roles.eq(61) | roles.eq(70)
        if not torch.equal(done, completion) or torch.any(terminal & ~done):
            raise ValueError("Completion targets disagree with their temporal roles")
        source = batch["event_supervision_weight"].to(logits)
        progress = convert_discrete_target_to_continuous(
            target, num_bins=cfg.progress_discrete_bins
        )
        scale, _ = late_keep_calibration_scale(
            progress,
            valid,
            done,
            roles,
            cfg.subtask_late_keep_loss_multiplier,
            cfg.subtask_late_keep_progress_min,
            cfg.subtask_late_keep_progress_max,
        )
        progress_loss = self._mean(
            -(target * logits.log_softmax(-1)).sum(-1),
            valid * (source * scale).unsqueeze(-1),
            batch,
        )
        gate = outputs.etg_decision_logits
        if gate is None or gate.shape != (len(roles), 2):
            raise ValueError("Expected binary event logits [batch, 2]")
        gate_weights = source
        fraction = cfg.subtask_internal_transition_language_fraction
        if fraction > 0:
            negatives = roles.eq(68) | roles.eq(71) | roles.eq(72) | roles.eq(73)
            gate_weights = compute_distributed_target_fraction_weights(
                source, roles.eq(69), negatives, fraction
            )["weights"]
        gate_loss = self._mean(
            F.cross_entropy(gate.float(), done.long(), reduction="none"),
            gate_weights * scale * (~initial),
            batch,
        )
        token_loss = outputs.lm_token_loss_map
        if token_loss is None:
            raise ValueError("Assistant-only token labels are required")
        token_mask = batch["instruction_token_mask"][:, 1:].to(token_loss)
        if token_mask.shape != token_loss.shape:
            raise ValueError(
                "JSON token mask does not align with shifted language losses"
            )
        language_rows = initial | internal | terminal
        counts = token_mask.sum(-1)
        if torch.any(language_rows & counts.eq(0)):
            raise ValueError("Planning rows must contain supervised JSON tokens")
        language_loss = self._mean(
            (token_loss * token_mask).sum(-1) / counts.clamp_min(1),
            source * language_rows,
            batch,
        )
        loss = (
            cfg.progress_loss_weight * progress_loss
            + cfg.subtask_etg_decision_loss_weight * gate_loss
            + cfg.subtask_ntp_loss_weight
            * cfg.subtask_instruction_loss_weight
            * language_loss
        )
        self.last_objectives = {
            "progress": progress_loss.detach(),
            "event": gate_loss.detach(),
            "language": language_loss.detach(),
        }
        return (loss, outputs) if return_outputs else loss
