"""Reuse exact FlashAttention padding indices inside one text-model forward."""

from contextvars import ContextVar
from functools import wraps
import importlib
import torch

_active = ContextVar("monitor_attention_unpadding", default=None)


def install(model):
    import transformers.modeling_flash_attention_utils as flash

    decoder = model.model.model.language_model
    if getattr(decoder, "_monitor_unpadding_installed", False):
        return decoder._monitor_unpadding_stats
    original_unpad = flash._get_unpad_data
    if not getattr(original_unpad, "_monitor_scoped_cache", False):

        @wraps(original_unpad)
        def unpad(mask):
            active = _active.get()
            if active is None:
                return original_unpad(mask)
            cache, stats = active
            try:
                version = mask._version
            except RuntimeError:
                # An inference tensor has no mutation counter. Never cache it.
                stats["uncacheable"] += 1
                return original_unpad(mask)
            key = id(mask), version
            found = cache.get(key)
            if found is not None and found[0] is mask:
                stats["hits"] += 1
                return found[1]
            value = original_unpad(mask)
            stats["misses"] += 1
            if len(cache) >= 8:
                cache.clear()
            cache[key] = mask, value  # Retain identity until this forward ends.
            return value

        unpad._monitor_scoped_cache = True
        flash._get_unpad_data = unpad
    original_forward = decoder.forward
    stats = dict(hits=0, misses=0, uncacheable=0, cloned_masks=0)
    implementation = importlib.import_module(type(decoder).__module__)
    original_mask = implementation.create_causal_mask
    if not getattr(original_mask, "_monitor_tracked_mask", False):

        @wraps(original_mask)
        def causal_mask(*args, **kwargs):
            mask = original_mask(*args, **kwargs)
            active = _active.get()
            if (
                active is not None
                and torch.is_tensor(mask)
                and mask.ndim == 2
                and torch.is_inference(mask)
            ):
                # Track the final shared mask, after the library has applied
                # boolean conversion, padding and indexed window selection.
                with torch.inference_mode(False):
                    mask = mask.clone()
                active[1]["cloned_masks"] += 1
            return mask

        causal_mask._monitor_tracked_mask = True
        implementation.create_causal_mask = causal_mask

    @wraps(original_forward)
    def forward(*args, **kwargs):
        token = _active.set(({}, stats))
        try:
            return original_forward(*args, **kwargs)
        finally:
            _active.reset(token)

    decoder.forward = forward
    decoder._monitor_unpadding_installed = True
    decoder._monitor_unpadding_stats = stats
    return stats
