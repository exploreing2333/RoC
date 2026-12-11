"""Preserve training MRoPE while masking observation keys during generation."""

from contextlib import contextmanager

import torch


@contextmanager
def preserve_generation_positions(backbone, clean_positions):
    """Restore clean prefill positions after Qwen's generation preparation.

    Qwen3-VL clears explicit position_ids in prepare_inputs_for_generation.
    Letting it reconstruct them from our *visibility* mask compresses masked
    observations and differs from training. Restore the already computed clean
    positions at the backbone boundary, with their matching cached RoPE delta.
    Attention visibility, tokens, images, weights and decoding policy are intact.
    """
    if clean_positions.ndim != 3 or clean_positions.shape[0] != 3:
        raise ValueError(
            "Expected clean multimodal positions shaped [3, batch, sequence]"
        )
    prompt_length = clean_positions.shape[-1]
    batch_size = clean_positions.shape[1]
    next_position = clean_positions.amax(dim=(0, 2)).unsqueeze(-1) + 1
    deltas = next_position - prompt_length

    def restore(module, args, kwargs):
        inputs = kwargs.get("input_ids")
        if inputs is None:
            inputs = kwargs.get("inputs_embeds")
        if inputs is None:
            raise ValueError("Generation backbone omitted input_ids and inputs_embeds")
        current_batch, length = inputs.shape[:2]
        cache_position = kwargs.get("cache_position")
        # Cached decode uses the clean delta installed by the first call.
        # Cache-free generation supplies the complete growing sequence instead.
        if length < prompt_length:
            return args, kwargs
        if cache_position is not None and int(cache_position[0]) != 0:
            return args, kwargs
        if current_batch % batch_size:
            raise ValueError("Generation batch does not expand the clean prompt batch")
        expansion = current_batch // batch_size
        positions = clean_positions
        if length > prompt_length:
            suffix = next_position + torch.arange(
                length - prompt_length, device=positions.device
            )
            positions = torch.cat(
                [positions, suffix.unsqueeze(0).expand(3, -1, -1)], dim=-1
            )
        kwargs["position_ids"] = positions.repeat_interleave(expansion, dim=1)
        module.rope_deltas = deltas.repeat_interleave(expansion, dim=0)
        return args, kwargs

    handle = backbone.register_forward_pre_hook(restore, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
