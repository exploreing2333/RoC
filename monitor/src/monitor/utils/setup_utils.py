"""Construct the monitor architecture and load an explicit local checkpoint."""

from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
import json
import os
import torch
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    Qwen3VLForConditionalGeneration,
)
from transformers.modeling_utils import no_init_weights
from monitor.configs.experiment_configs import ModelConfig
from monitor.models.subtask_rbm import SubtaskRBM
from monitor.utils.logger import get_logger

logger = get_logger()


def _get_checkpoint_safetensors_files(
    checkpoint_path: Path, prefer_model_shards: bool = False
) -> list[Path]:
    """Return checkpoint safetensors files, optionally preferring full model shards over sidecar adapter files."""
    if prefer_model_shards:
        index_path = checkpoint_path / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path) as f:
                index_data = json.load(f)
            weight_files = sorted(set(index_data.get("weight_map", {}).values()))
            indexed_files = [
                checkpoint_path / name
                for name in weight_files
                if (checkpoint_path / name).exists()
            ]
            if indexed_files:
                return indexed_files

        model_shards = sorted(checkpoint_path.glob("model*.safetensors"))
        if model_shards:
            return model_shards

    return sorted(checkpoint_path.glob("*.safetensors"))


def _load_monitor4b_into_subtask_model(model: SubtaskRBM, checkpoint_path: str) -> bool:
    """Overlay the bare-RBM Monitor-4B weights onto ``SubtaskRBM``.

    Monitor-4B saved a bare ``Qwen3VLModel`` below ``model``.  The new
    architecture owns ``Qwen3VLForConditionalGeneration`` below ``model``, so
    the old vision/language keys acquire one additional ``.model`` component.
    The original success head is loaded byte-for-byte as the initialization of
    the compact planner's boundary-done head.  Its supervision is then changed
    from whole-task success to the explicit boundary protocol.  Preference and
    frame-pooling tensors are not part of the new model.  Loading shard-by-shard
    avoids a second full 4B state dict in CPU memory.
    """
    checkpoint = Path(checkpoint_path)
    files = _get_checkpoint_safetensors_files(checkpoint, prefer_model_shards=True)
    if not files:
        raise FileNotFoundError(f"No model safetensors found in {checkpoint}")

    # Retain one reference-only state dict for shape validation.  Rebuilding it
    # for every tensor is especially costly for a 4B checkpoint.
    destination_state = model.state_dict()
    destination_keys = set(destination_state)
    destination_shapes = {
        key: tensor.shape for key, tensor in destination_state.items()
    }
    loaded_destination_keys = set()
    ignored_prefixes = (
        "preference_head.",
        "similarity_head.",
        "frame_pool_attn.",
    )
    unexpected_source_keys = []
    expanded_vocab_from_source = False

    def map_key(key: str) -> str | None:
        if key.startswith("model.language_model."):
            return "model.model.language_model." + key.removeprefix(
                "model.language_model."
            )
        if key.startswith("model.visual."):
            return "model.model.visual." + key.removeprefix("model.visual.")
        if key.startswith("progress_head."):
            return key
        if key.startswith("success_head."):
            return key
        if key.startswith(ignored_prefixes):
            return None
        return key

    for path in files:
        source_state = load_file(str(path))
        shard_state = {}
        for source_key, value in source_state.items():
            destination_key = map_key(source_key)
            if destination_key is None:
                continue
            if destination_key not in destination_keys:
                unexpected_source_keys.append(source_key)
                continue
            expected_shape = destination_shapes[destination_key]
            if value.shape != expected_shape:
                # Subtask status/instruction markers add tokenizer rows that
                # do not exist in the source Monitor checkpoint.  Preserve
                # the newly initialized suffix while copying every pretrained
                # embedding row exactly.  Other shape mismatches remain hard
                # errors so architecture drift cannot pass silently.
                is_vocab_matrix = destination_key.endswith(
                    ("embed_tokens.weight", "lm_head.weight")
                )
                prefix_compatible = (
                    is_vocab_matrix
                    and value.ndim == len(expected_shape)
                    and value.shape[0] < expected_shape[0]
                    and tuple(value.shape[1:]) == tuple(expected_shape[1:])
                )
                if not prefix_compatible:
                    raise ValueError(
                        f"Checkpoint tensor shape mismatch for {source_key} -> {destination_key}: "
                        f"checkpoint={tuple(value.shape)}, model={tuple(expected_shape)}"
                    )
                expanded_value = destination_state[destination_key].detach().clone()
                expanded_value[: value.shape[0]].copy_(value)
                shard_state[destination_key] = expanded_value
                expanded_vocab_from_source = True
            else:
                shard_state[destination_key] = value
            loaded_destination_keys.add(destination_key)
        if shard_state:
            model.load_state_dict(shard_state, strict=False)

    # The old checkpoint has no independent lm_head because its backbone was
    # bare.  It is reconstructed by tying the official conditional head to the
    # loaded input embedding table.
    model.model.tie_weights()

    required = {
        key
        for key in destination_keys
        if key.startswith("model.model.language_model.")
        or key.startswith("model.model.visual.")
        or key.startswith("progress_head.")
        or key.startswith("success_head.")
    }
    missing_required = sorted(required - loaded_destination_keys)
    if missing_required:
        preview = ", ".join(missing_required[:8])
        raise RuntimeError(
            f"Monitor-4B initialization missed {len(missing_required)} required backbone/progress tensors: {preview}"
        )
    if not any(key.startswith("progress_head.") for key in loaded_destination_keys):
        raise RuntimeError("Monitor-4B progress_head was not loaded")
    if getattr(model, "use_success_head", True) and not any(
        key.startswith("success_head.") for key in loaded_destination_keys
    ):
        raise RuntimeError(
            "Monitor-4B success_head was not loaded as the boundary-done head initializer"
        )

    state_keys = {
        key
        for key in destination_keys
        if key.startswith("state_projector.")
        or key
        in {
            "state_gate",
            "robot_state_mean",
            "robot_state_std",
        }
    }
    loaded_state_keys = state_keys & loaded_destination_keys
    checkpoint_declares_state = False
    for config_path in (
        checkpoint / "config.yaml",
        checkpoint.parent / "config.yaml",
    ):
        if not config_path.is_file():
            continue
        with config_path.open(encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        checkpoint_declares_state = bool(
            (payload.get("model") or {}).get("use_robot_state", False)
        )
        break
    if getattr(model, "use_robot_state", False):
        if loaded_state_keys and loaded_state_keys != state_keys:
            missing_state = sorted(state_keys - loaded_state_keys)
            raise RuntimeError(
                "State-aware checkpoint contains an incomplete robot-state "
                f"adapter: missing {missing_state}"
            )
        if checkpoint_declares_state and loaded_state_keys != state_keys:
            raise RuntimeError(
                "Checkpoint declares use_robot_state=true but does not "
                "contain the complete state adapter and normalization"
            )
        if loaded_state_keys:
            expected_mean = torch.tensor(
                model.model_config.robot_state_mean,
                dtype=model.robot_state_mean.dtype,
                device=model.robot_state_mean.device,
            )
            expected_std = torch.tensor(
                model.model_config.robot_state_std,
                dtype=model.robot_state_std.dtype,
                device=model.robot_state_std.device,
            )
            if not torch.equal(
                model.robot_state_mean, expected_mean
            ) or not torch.equal(model.robot_state_std, expected_std):
                raise RuntimeError(
                    "Checkpoint robot-state normalization differs from "
                    "its saved experiment config"
                )
            logger.info(
                "Loaded complete {} robot-state adapter from checkpoint",
                model.model_config.robot_state_schema,
            )
        else:
            logger.info(
                "Initializing new {} robot-state adapter from the "
                "state-free base checkpoint",
                model.model_config.robot_state_schema,
            )

    embedding = model.model.model.language_model.embed_tokens.weight
    lm_head = model.model.lm_head.weight
    if embedding.data_ptr() != lm_head.data_ptr():
        raise RuntimeError(
            "Qwen LM head is not tied to input embeddings after checkpoint loading"
        )

    if unexpected_source_keys:
        logger.warning(
            "Ignored {} unexpected old-checkpoint tensors; first entries: {}",
            len(unexpected_source_keys),
            unexpected_source_keys[:5],
        )
    logger.info(
        "Loaded Monitor-4B into SubtaskRBM: {} required tensors, {} total tensors",
        len(required),
        len(loaded_destination_keys),
    )
    return expanded_vocab_from_source


def _initialize_subtask_special_token_embeddings(
    model: SubtaskRBM, tokenizer: AutoTokenizer
) -> None:
    """Warm-start new structured-output rows from existing semantic tokens."""
    embedding = model.get_input_embeddings().weight
    seeds = {
        "<|instruction_token|>": "instruction",
        "<|plan_token|>": "plan",
        "<|done_token|>": "completion",
    }
    if getattr(model, "use_visual_subtask_grounding_token", False):
        seeds["<|subtask_ground_token|>"] = "visual task state"
    if getattr(model, "use_robot_state", False):
        seeds["<|robot_state|>"] = "state"
    with torch.no_grad():
        for special_token, seed_text in seeds.items():
            destination_id = tokenizer.convert_tokens_to_ids(special_token)
            source_ids = tokenizer.encode(seed_text, add_special_tokens=False)
            source_ids = [
                token_id for token_id in source_ids if token_id != destination_id
            ]
            if destination_id is None or destination_id < 0 or not source_ids:
                raise ValueError(
                    f"Could not initialize {special_token} from semantic seed {seed_text!r}"
                )
            source_tensor = torch.tensor(
                source_ids, device=embedding.device, dtype=torch.long
            )
            embedding[destination_id].copy_(
                embedding.index_select(0, source_tensor).mean(dim=0)
            )
    model.tie_weights()
    logger.info(
        "Initialized structured instruction/plan/completion markers from "
        "pretrained semantic embeddings"
    )


def _add_special_tokens_and_resize(
    cfg: ModelConfig, processor: AutoProcessor, base_model: Any
) -> None:
    """
    Add RBM special tokens and resize token embeddings if needed.

    Args:
        cfg: Model configuration
        processor: Processor with tokenizer
        base_model: Base model to resize embeddings for
    """
    # Add RBM special tokens if they don't exist
    special_tokens = [
        "<|split_token|>",
        "<|reward_token|>",
        "<|pref_token|>",
        "<|sim_token|>",
        "<|prog_token|>",  # Per-frame progress token
    ]
    if cfg.model_type == "subtask_rbm":
        # Structured outputs stay on Qwen's tied LM head.  Qwen already has
        # atomic keep/advance/rollback tokens; only the instruction boundary
        # needs a new marker so action and payload are independently measurable.
        special_tokens.extend(
            [
                "<|instruction_token|>",
                "<|plan_token|>",
                "<|done_token|>",
            ]
        )
        if getattr(cfg, "use_visual_subtask_grounding_token", False):
            special_tokens.append("<|subtask_ground_token|>")
        if getattr(cfg, "use_robot_state", False):
            special_tokens.append("<|robot_state|>")
    logger.info(f"Before adding special tokens: {len(processor.tokenizer.get_vocab())}")
    num_added = 0
    for token in special_tokens:
        if token not in processor.tokenizer.get_vocab():
            added = processor.tokenizer.add_special_tokens(
                {"additional_special_tokens": [token]}
            )
            num_added += added

    logger.info(f"Added {num_added} special tokens")

    if cfg.model_type == "subtask_rbm":
        # These rows are explicitly initialized from semantic seed tokens after
        # Monitor weights are overlaid; skip slow covariance initialization.
        base_model.resize_token_embeddings(
            len(processor.tokenizer), mean_resizing=False
        )
    else:
        base_model.resize_token_embeddings(len(processor.tokenizer))
    logger.info(f"Resized token embeddings to {len(processor.tokenizer)}")


def setup_model_and_processor(
    cfg: ModelConfig, hf_model_id: str = "", *, processor_path=None
):
    if (
        cfg.model_type != "subtask_rbm"
        or cfg.use_unsloth
        or cfg.use_peft
        or cfg.quantization
    ):
        raise ValueError(
            "This monitor release supports the full-precision subtask architecture"
        )
    location = str(Path(hf_model_id or cfg.base_model_id).expanduser().resolve())
    if not Path(location).expanduser().is_dir():
        raise ValueError(
            "An existing local checkpoint or base-model directory is required"
        )
    processor_location = str(Path(processor_path or location).expanduser().resolve())
    processor = AutoProcessor.from_pretrained(
        processor_location,
        trust_remote_code=False,
        local_files_only=True,
        do_sample_frames=False,
        padding_side="left",
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    dtype = getattr(torch, cfg.torch_dtype)
    backend = (
        "flash_attention_2"
        if os.environ.get("MONITOR_REQUIRE_FLASH_ATTN") == "1"
        else "sdpa"
    )
    if hf_model_id:
        if not Path(hf_model_id).is_dir():
            raise FileNotFoundError(
                "Monitor checkpoint must be an existing local directory"
            )
        config = AutoConfig.from_pretrained(
            location, trust_remote_code=False, local_files_only=True
        )
        config._attn_implementation = backend
        with no_init_weights():
            backbone = Qwen3VLForConditionalGeneration(config)
        backbone.to(dtype=dtype)
    else:
        backbone = Qwen3VLForConditionalGeneration.from_pretrained(
            location,
            torch_dtype=dtype,
            attn_implementation=backend,
            trust_remote_code=False,
            local_files_only=True,
        )
    _add_special_tokens_and_resize(cfg, processor, backbone)
    model = SubtaskRBM(
        config=backbone.config,
        processor=processor,
        tokenizer=processor.tokenizer,
        base_model=backbone,
        base_model_id=cfg.base_model_id,
        model_config=cfg,
    )
    if hf_model_id:
        expanded = _load_monitor4b_into_subtask_model(model, location)
        if expanded:
            _initialize_subtask_special_token_embeddings(model, processor.tokenizer)
    return processor.tokenizer, processor, model
