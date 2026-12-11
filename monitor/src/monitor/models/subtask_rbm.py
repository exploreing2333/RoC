"""Qwen3-VL subtask planner with the original Monitor progress head."""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, LogitsProcessor, PreTrainedModel
from monitor.robot_state import (
    MAX_ROBOT_STATE_FRAMES,
    ROBOT_STATE_DIM,
    ROBOT_STATE_SCHEMA,
    ROBOT_STATE_TOKEN,
    validate_robot_state_schema,
)
from monitor.subtask_planner import PLANNER_ACTIONS

try:
    from transformers import Qwen3VLForConditionalGeneration
except ImportError as exc:
    raise ImportError("SubtaskRBM requires transformers with Qwen3-VL support") from exc


@dataclass
class SubtaskModelOutput:
    """Outputs needed by the joint continuous-progress / NTP trainer."""

    progress_logits: torch.Tensor
    done_logits: Optional[torch.Tensor] = None
    done_success_component_logits: Optional[torch.Tensor] = None
    done_language_component_logits: Optional[torch.Tensor] = None
    conditioned_subtask_progress_logits: Optional[torch.Tensor] = None
    lm_loss: Optional[torch.Tensor] = None
    lm_token_correct: Optional[torch.Tensor] = None
    lm_token_count: Optional[torch.Tensor] = None
    lm_token_loss_map: Optional[torch.Tensor] = None
    lm_token_prediction_map: Optional[torch.Tensor] = None
    lm_token_correct_map: Optional[torch.Tensor] = None
    action_logits: Optional[torch.Tensor] = None
    action_full_vocab_valid: Optional[torch.Tensor] = None
    visual_subtask_grounding_hidden: Optional[torch.Tensor] = None
    visual_subtask_target_embedding: Optional[torch.Tensor] = None
    adjacent_subtask_contrastive_logits: Optional[torch.Tensor] = None
    etg_decision_logits: Optional[torch.Tensor] = None
    public_context: Optional["SubtaskPublicContext"] = None


@dataclass
class NativeHiddenState:
    """One named, padded slice of Monitor's native hidden space."""

    hidden_states: torch.Tensor
    attention_mask: torch.BoolTensor


@dataclass
class SubtaskPublicContext:
    """Stable hidden-state contract consumed by the future TMD adapter.

    Every tensor keeps Monitor's native hidden width (2560 for Monitor-4B).
    The instruction slice contains only the complete task instruction, while
    current progress contains the final causal estimate. State contains the
    configured trailing causal state window, ending at the current
    observation. A subtask slice is present only after explicitly requested
    decoding.
    """

    instruction: NativeHiddenState
    current_progress: NativeHiddenState
    current_state: NativeHiddenState
    subtask: Optional[NativeHiddenState] = None


@dataclass
class SubtaskGenerationOutput:
    """Autoregressive tokens and progress from their shared prompt prefill."""

    sequences: torch.LongTensor
    progress_logits: torch.Tensor
    done_logits: Optional[torch.Tensor] = None
    done_success_component_logits: Optional[torch.Tensor] = None
    done_language_component_logits: Optional[torch.Tensor] = None
    conditioned_subtask_progress_logits: Optional[torch.Tensor] = None
    etg_decision_logits: Optional[torch.Tensor] = None
    public_context: Optional[SubtaskPublicContext] = None


class _NumericDoneJSONTokenProcessor(LogitsProcessor):
    """Render one Monitor success decision as the joint-JSON boolean.

    The success head remains the only classifier. This processor only copies
    its thresholded value into the autoregressive sequence so later subtask
    tokens receive exactly the deployed done decision as causal context.
    """

    def __init__(
        self,
        *,
        done_logits_getter,
        prompt_length: int,
        boolean_offset: int,
        true_token_id: int,
        false_token_id: int,
    ):
        self.done_logits_getter = done_logits_getter
        self.prompt_length = int(prompt_length)
        self.boolean_offset = int(boolean_offset)
        self.true_token_id = int(true_token_id)
        self.false_token_id = int(false_token_id)
        self.force_call_count = 0

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        generated_count = int(input_ids.shape[-1]) - self.prompt_length
        if generated_count != self.boolean_offset:
            return scores
        done_logits = self.done_logits_getter()
        if done_logits is None:
            raise RuntimeError(
                "Numeric done was not captured before the JSON boolean step"
            )
        if done_logits.ndim != 2 or done_logits.shape[1] != 1:
            raise RuntimeError(
                f"Shared done requires one numeric logit per prompt, got {tuple(done_logits.shape)}"
            )
        if scores.shape[0] % done_logits.shape[0] != 0:
            raise RuntimeError(
                f"Generation expanded shared-done rows incompatibly: scores={scores.shape[0]}, done={done_logits.shape[0]}"
            )
        expansion = scores.shape[0] // done_logits.shape[0]
        predicted_true = done_logits[:, 0].ge(0).repeat_interleave(expansion)
        selected = torch.where(
            predicted_true,
            predicted_true.new_full((), self.true_token_id, dtype=torch.long),
            predicted_true.new_full((), self.false_token_id, dtype=torch.long),
        )
        forced_scores = torch.full_like(scores, -torch.inf)
        forced_scores.scatter_(1, selected.to(device=scores.device).unsqueeze(1), 0.0)
        self.force_call_count += 1
        return forced_scores


class _JointDoneLogOpinionPoolProcessor(LogitsProcessor):
    """Render one equally pooled completion decision into joint JSON.

    The Monitor success head and the autoregressive true/false margin are
    treated as two probabilistic opinions about the same binary variable.  An
    equal-weight logarithmic opinion pool averages their log-odds.  Only the
    pooled logit is exposed and only its selected boolean is fed to subsequent
    subtask decoding.
    """

    def __init__(
        self,
        *,
        success_logits_getter,
        prompt_length: int,
        boolean_offset: int,
        true_token_id: int,
        false_token_id: int,
    ):
        self.success_logits_getter = success_logits_getter
        self.prompt_length = int(prompt_length)
        self.boolean_offset = int(boolean_offset)
        self.true_token_id = int(true_token_id)
        self.false_token_id = int(false_token_id)
        self.force_call_count = 0
        self.joint_done_logits = None
        self.success_component_logits = None
        self.language_component_logits = None

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        generated_count = int(input_ids.shape[-1]) - self.prompt_length
        if generated_count != self.boolean_offset:
            return scores
        success_logits = self.success_logits_getter()
        if success_logits is None:
            raise RuntimeError(
                "Success logits were not captured before joint done decoding"
            )
        if success_logits.ndim != 2 or success_logits.shape[1] != 1:
            raise RuntimeError(
                f"Joint done requires one success logit per prompt, got {tuple(success_logits.shape)}"
            )
        if scores.shape[0] % success_logits.shape[0] != 0:
            raise RuntimeError(
                f"Generation expanded joint-done rows incompatibly: scores={scores.shape[0]}, success={success_logits.shape[0]}"
            )
        expansion = scores.shape[0] // success_logits.shape[0]
        expanded_success = success_logits[:, 0].repeat_interleave(expansion)
        language_margin = (
            scores[:, self.true_token_id] - scores[:, self.false_token_id]
        ).float()
        joint_margin = 0.5 * (expanded_success.float() + language_margin)
        forced_scores = torch.full_like(scores, -torch.inf)
        forced_scores[:, self.false_token_id] = 0.0
        forced_scores[:, self.true_token_id] = joint_margin.to(scores.dtype)
        self.success_component_logits = expanded_success.reshape(
            success_logits.shape[0], expansion
        )[:, 0].unsqueeze(1)
        self.language_component_logits = language_margin.reshape(
            success_logits.shape[0], expansion
        )[:, 0].unsqueeze(1)
        self.joint_done_logits = joint_margin.reshape(
            success_logits.shape[0], expansion
        )[:, 0].unsqueeze(1)
        self.force_call_count += 1
        return forced_scores


class SubtaskRBM(PreTrainedModel, GenerationMixin):
    """Conditional Qwen3-VL plus a Monitor-compatible progress MLP.

    ``model`` is the official ``Qwen3VLForConditionalGeneration`` object.  Its
    tied LM head generates the dynamic plan and predicts an absolute ordinal
    plus plan payload after commit. Legacy keep/advance/rollback checkpoints
    remain readable. The extra
    ``progress_head`` deliberately has the exact Monitor 4B parameter names
    and shape, allowing that head to be loaded directly from the original
    checkpoint.
    """

    config_class = Qwen3VLForConditionalGeneration.config_class
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _tied_weights_keys = ["model.lm_head.weight"]

    def __init__(
        self,
        config,
        processor,
        tokenizer,
        base_model=None,
        base_model_id=None,
        model_config=None,
    ):
        super().__init__(config)
        self.model = (
            base_model
            if base_model is not None
            else Qwen3VLForConditionalGeneration(config)
        )
        self.preserve_masked_generation_positions = bool(
            getattr(model_config, "preserve_masked_generation_positions", False)
        )
        if not isinstance(self.model, Qwen3VLForConditionalGeneration):
            raise TypeError(
                "SubtaskRBM requires Qwen3VLForConditionalGeneration as base_model"
            )
        hidden_size = config.text_config.hidden_size
        progress_bins = int(getattr(model_config, "progress_discrete_bins", 10) or 10)
        progress_loss_type = str(
            getattr(model_config, "progress_loss_type", "discrete")
        ).lower()
        if progress_loss_type != "discrete":
            raise ValueError(
                "SubtaskRBM preserves Monitor's discrete C51 progress training; use progress_loss_type='discrete'"
            )
        self.progress_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, progress_bins),
        )
        self.use_success_head = bool(getattr(model_config, "use_success_head", True))
        self.use_numeric_done_as_language_token = bool(
            getattr(model_config, "use_numeric_done_as_language_token", False)
        )
        self.use_joint_done_log_opinion_pool = bool(
            getattr(model_config, "use_joint_done_log_opinion_pool", False)
        )
        self.use_causal_etg_decision = bool(
            getattr(model_config, "use_causal_etg_decision", False)
        )
        self.causal_etg_binary_advance = bool(
            getattr(model_config, "causal_etg_binary_advance", False)
        )
        if self.causal_etg_binary_advance and (not self.use_causal_etg_decision):
            raise ValueError("Binary ETG advance mode requires use_causal_etg_decision")
        if (
            self.use_numeric_done_as_language_token
            and self.use_joint_done_log_opinion_pool
        ):
            raise ValueError(
                "Success-only and joint-opinion-pool done modes are exclusive"
            )
        if (
            self.use_numeric_done_as_language_token
            or self.use_joint_done_log_opinion_pool
        ) and (not self.use_success_head):
            raise ValueError("Shared done modes require the Monitor success head")
        if self.use_causal_etg_decision and self.use_success_head:
            raise ValueError(
                "Causal ETG is the sole completion decision and must replace, not supplement, the numeric success head"
            )
        self.success_head = (
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.LayerNorm(hidden_size // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size // 2, 1),
            )
            if self.use_success_head
            else None
        )
        model_dtype = next(self.model.parameters()).dtype
        self.progress_head.to(dtype=model_dtype)
        if self.success_head is not None:
            self.success_head.to(dtype=model_dtype)
        self.processor = processor
        self.tokenizer = tokenizer
        self.base_model_id = base_model_id
        self.model_config = model_config
        self.use_per_frame_progress_token = True
        self.use_multi_image = True
        self.use_robot_state = bool(getattr(model_config, "use_robot_state", False))
        self.robot_state_public_history_frames = int(
            getattr(model_config, "robot_state_public_history_frames", 1)
        )
        if not 1 <= self.robot_state_public_history_frames <= MAX_ROBOT_STATE_FRAMES:
            raise ValueError("robot_state_public_history_frames must be in [1, 8]")
        self.native_hidden_size = int(hidden_size)
        self.robot_state_token_id = None
        self.state_projector = None
        self.state_gate = None
        if self.use_robot_state:
            validate_robot_state_schema(
                getattr(model_config, "robot_state_schema", None)
            )
            state_dim = int(getattr(model_config, "robot_state_dim", ROBOT_STATE_DIM))
            if state_dim != ROBOT_STATE_DIM:
                raise ValueError(
                    f"{ROBOT_STATE_SCHEMA} requires robot_state_dim={ROBOT_STATE_DIM}, got {state_dim}"
                )
            state_mean = list(getattr(model_config, "robot_state_mean", []) or [])
            state_std = list(getattr(model_config, "robot_state_std", []) or [])
            if (
                len(state_mean) != ROBOT_STATE_DIM
                or len(state_std) != ROBOT_STATE_DIM
                or any((float(value) <= 0.0 for value in state_std))
            ):
                raise ValueError(
                    "State-aware SubtaskRBM requires 14 finite means and 14 strictly positive standard deviations"
                )
            state_mean_tensor = torch.tensor(state_mean, dtype=torch.float32)
            state_std_tensor = torch.tensor(state_std, dtype=torch.float32)
            if (
                not torch.isfinite(state_mean_tensor).all()
                or not torch.isfinite(state_std_tensor).all()
            ):
                raise ValueError("Robot-state normalization must be finite")
            state_dropout = float(getattr(model_config, "robot_state_dropout", 0.0))
            if state_dropout != 0.0:
                raise ValueError(
                    "robot_state_dropout must remain zero for the v1 train/deployment contract"
                )
            self.robot_state_normalization = str(
                getattr(model_config, "robot_state_normalization", "legacy_zscore")
            ).lower()
            if self.robot_state_normalization not in {
                "legacy_zscore",
                "tmd_zscore_clamp",
            }:
                raise ValueError(
                    "robot_state_normalization must be 'legacy_zscore' or 'tmd_zscore_clamp'"
                )
            self.robot_state_norm_epsilon = float(
                getattr(model_config, "robot_state_norm_epsilon", 1e-08)
            )
            self.robot_state_clip_value = float(
                getattr(model_config, "robot_state_clip_value", 5.0)
            )
            if (
                self.robot_state_norm_epsilon <= 0.0
                or self.robot_state_clip_value <= 0.0
            ):
                raise ValueError("Robot-state epsilon and clamp value must be positive")
            adapter_width = max(1, hidden_size // 4)
            self.state_projector = nn.Sequential(
                nn.Linear(ROBOT_STATE_DIM, adapter_width),
                nn.GELU(),
                nn.Linear(adapter_width, hidden_size),
                nn.LayerNorm(hidden_size),
            )
            self.state_projector.to(dtype=model_dtype)
            self.state_gate = nn.Parameter(
                torch.tensor(
                    float(getattr(model_config, "robot_state_gate_init", -3.0)),
                    dtype=torch.float32,
                )
            )
            self.register_buffer("robot_state_mean", state_mean_tensor, persistent=True)
            self.register_buffer("robot_state_std", state_std_tensor, persistent=True)
            self.robot_state_token_id = tokenizer.convert_tokens_to_ids(
                ROBOT_STATE_TOKEN
            )
            if (
                self.robot_state_token_id is None
                or self.robot_state_token_id < 0
                or self.robot_state_token_id == tokenizer.unk_token_id
            ):
                raise ValueError(f"Tokenizer does not contain {ROBOT_STATE_TOKEN}")
        else:
            self.robot_state_normalization = "disabled"
            self.robot_state_norm_epsilon = 1e-08
            self.robot_state_clip_value = 5.0
        self.progress_token_id = tokenizer.convert_tokens_to_ids("<|prog_token|>")
        if self.progress_token_id is None or self.progress_token_id < 0:
            raise ValueError("Tokenizer does not contain <|prog_token|>")
        self.action_token_ids = []
        for action in PLANNER_ACTIONS:
            token_ids = tokenizer.encode(action, add_special_tokens=False)
            if len(token_ids) != 1:
                raise ValueError(
                    f"Planner action {action!r} must be one tokenizer token"
                )
            self.action_token_ids.append(token_ids[0])
        self.etg_decision_names = (
            ("keep", "advance")
            if self.causal_etg_binary_advance
            else ("keep", "change", "complete")
        )
        self.etg_decision_token_ids = []
        for decision in self.etg_decision_names:
            token_ids = tokenizer.encode(decision, add_special_tokens=False)
            if len(token_ids) != 1:
                raise ValueError(
                    f"Causal ETG decision {decision!r} must be one tokenizer token"
                )
            self.etg_decision_token_ids.append(int(token_ids[0]))
        self.instruction_token_id = tokenizer.convert_tokens_to_ids(
            "<|instruction_token|>"
        )
        self.plan_token_id = tokenizer.convert_tokens_to_ids("<|plan_token|>")
        self.done_token_id = tokenizer.convert_tokens_to_ids("<|done_token|>")
        true_ids = tokenizer.encode("true", add_special_tokens=False)
        false_ids = tokenizer.encode("false", add_special_tokens=False)
        if len(true_ids) != 1 or len(false_ids) != 1:
            raise ValueError("SubtaskRBM requires single-token JSON true/false values")
        self.true_token_id = int(true_ids[0])
        self.false_token_id = int(false_ids[0])
        self.use_visual_subtask_grounding_token = bool(
            getattr(model_config, "use_visual_subtask_grounding_token", False)
        )
        self.visual_subtask_ground_token_id = (
            tokenizer.convert_tokens_to_ids("<|subtask_ground_token|>")
            if self.use_visual_subtask_grounding_token
            else None
        )
        for token_name, token_id in (
            ("<|instruction_token|>", self.instruction_token_id),
            ("<|plan_token|>", self.plan_token_id),
            ("<|done_token|>", self.done_token_id),
        ):
            if token_id is None or token_id < 0 or token_id == tokenizer.unk_token_id:
                raise ValueError(f"Tokenizer does not contain {token_name}")
        if self.use_visual_subtask_grounding_token and (
            self.visual_subtask_ground_token_id is None
            or self.visual_subtask_ground_token_id < 0
            or self.visual_subtask_ground_token_id == tokenizer.unk_token_id
        ):
            raise ValueError("Tokenizer does not contain <|subtask_ground_token|>")
        self.model.tie_weights()

    def get_backbone(self):
        return self.model.model

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        return self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        return self.model.set_output_embeddings(new_embeddings)

    def tie_weights(self, *args, **kwargs):
        return self.model.tie_weights(*args, **kwargs)

    def gradient_checkpointing_enable(self, **kwargs):
        result = self.model.gradient_checkpointing_enable(**kwargs)
        if any(
            (
                "lora_" in name and parameter.requires_grad
                for (name, parameter) in self.named_parameters()
            )
        ):
            self.enable_input_require_grads()
        return result

    def gradient_checkpointing_disable(self):
        result = self.model.gradient_checkpointing_disable()
        if hasattr(self, "_require_grads_hook"):
            self.disable_input_require_grads()
        return result

    def generate(self, *args, **kwargs):
        if not self.use_robot_state:
            return self.model.generate(*args, **kwargs)
        robot_states = kwargs.pop("robot_states", None)
        robot_state_mask = kwargs.pop("robot_state_mask", None)
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            raise ValueError("State-aware generation requires input_ids")
        inputs_embeds = self._build_state_aware_inputs_embeds(
            input_ids, robot_states, robot_state_mask
        )
        kwargs["inputs_embeds"] = inputs_embeds
        return self.model.generate(*args, **kwargs)

    def generate_with_progress(self, *args, **kwargs) -> SubtaskGenerationOutput:
        """Generate text and score progress from one multimodal prefill.

        The regular training ``forward`` remains cache-free and memory
        efficient. At inference, calling ``forward`` and then ``generate``
        would encode the same images and prefill the same prompt twice.
        Official Qwen generation already performs the one prefill needed for
        autoregressive decoding. Capture its final hidden states at the Qwen
        backbone boundary, apply the unchanged progress head there, and let
        the official generation loop continue with its own KV cache.

        No generation logits, cache entries, prompts, or decoding decisions
        are modified by this hook.
        """
        return_public_context = bool(kwargs.pop("return_public_context", False))
        instruction_context_mask = kwargs.pop("instruction_context_mask", None)
        planner_protocol_id = kwargs.pop("planner_protocol_id", None)
        completed_history_attention_token_mask = kwargs.pop(
            "completed_history_attention_token_mask", None
        )
        observation_attention_token_mask = kwargs.pop(
            "observation_attention_token_mask", None
        )
        if return_public_context and instruction_context_mask is None:
            raise ValueError(
                "return_public_context=True requires instruction_context_mask"
            )
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            raise ValueError(
                "generate_with_progress requires input_ids so progress-token positions remain aligned with the generation prompt"
            )
        if input_ids.ndim != 2:
            raise ValueError(
                f"generate_with_progress expects input_ids with shape [batch, sequence], got {tuple(input_ids.shape)}"
            )
        position_context = nullcontext()
        if (
            completed_history_attention_token_mask is not None
            or observation_attention_token_mask is not None
        ):
            (masked_attention, clean_position_ids) = (
                self._prepare_completed_history_visibility(
                    input_ids=input_ids,
                    attention_mask=kwargs.get("attention_mask"),
                    history_token_mask=completed_history_attention_token_mask,
                    observation_token_mask=observation_attention_token_mask,
                    position_ids=kwargs.get("position_ids"),
                    image_grid_thw=kwargs.get("image_grid_thw"),
                    video_grid_thw=kwargs.get("video_grid_thw"),
                )
            )
            kwargs["attention_mask"] = masked_attention
            kwargs["position_ids"] = clean_position_ids
            if (
                getattr(self, "preserve_masked_generation_positions", False)
                and clean_position_ids is not None
                and any(
                    (
                        mask is not None and bool(torch.any(mask))
                        for mask in (
                            completed_history_attention_token_mask,
                            observation_attention_token_mask,
                        )
                    )
                )
            ):
                from monitor.models.masked_generation_positions import (
                    preserve_generation_positions,
                )

                position_context = preserve_generation_positions(
                    self.model.model, clean_position_ids
                )
        progress_logits = None
        done_logits = None
        done_success_component_logits = None
        done_language_component_logits = None
        conditioned_subtask_progress_logits = None
        etg_decision_logits = None
        public_context = None
        (prompt_batch_size, prompt_length) = input_ids.shape
        shared_done_processor = None
        shared_done_enabled = bool(
            getattr(self, "use_numeric_done_as_language_token", False)
        ) or bool(getattr(self, "use_joint_done_log_opinion_pool", False))
        if shared_done_enabled:
            if planner_protocol_id is None or not bool(
                torch.all(planner_protocol_id.eq(6)).item()
            ):
                raise ValueError(
                    "Shared done decoding requires a homogeneous causal-planner generation batch"
                )
            if bool(kwargs.get("do_sample", False)):
                raise ValueError(
                    "Shared done deployment is deterministic and does not support sampled generation"
                )
            if (
                int(kwargs.get("num_beams", 1)) != 1
                or int(kwargs.get("num_return_sequences", 1)) != 1
            ):
                raise ValueError(
                    "Shared done currently requires one greedy sequence per prompt"
                )
            json_prefix_ids = self.tokenizer.encode(
                '{"done":', add_special_tokens=False
            )
            true_ids = self.tokenizer.encode("true", add_special_tokens=False)
            false_ids = self.tokenizer.encode("false", add_special_tokens=False)
            if not json_prefix_ids or len(true_ids) != 1 or len(false_ids) != 1:
                raise ValueError(
                    "Shared done requires a non-empty JSON prefix and single-token true/false values"
                )
            max_new_tokens = kwargs.get("max_new_tokens")
            if max_new_tokens is not None and int(max_new_tokens) <= len(
                json_prefix_ids
            ):
                raise ValueError(
                    "max_new_tokens is too small to emit the shared done boolean"
                )
            if self.use_joint_done_log_opinion_pool:
                shared_done_processor = _JointDoneLogOpinionPoolProcessor(
                    success_logits_getter=lambda: done_success_component_logits,
                    prompt_length=prompt_length,
                    boolean_offset=len(json_prefix_ids),
                    true_token_id=true_ids[0],
                    false_token_id=false_ids[0],
                )
            else:
                shared_done_processor = _NumericDoneJSONTokenProcessor(
                    done_logits_getter=lambda: done_logits,
                    prompt_length=prompt_length,
                    boolean_offset=len(json_prefix_ids),
                    true_token_id=true_ids[0],
                    false_token_id=false_ids[0],
                )
            existing_processors = kwargs.pop("logits_processor", None)
            processors = (
                [] if existing_processors is None else list(existing_processors)
            )
            processors.append(shared_done_processor)
            kwargs["logits_processor"] = processors

        def capture_prefill_hidden(_module, _module_inputs, module_output):
            nonlocal progress_logits, done_logits
            nonlocal done_success_component_logits
            nonlocal conditioned_subtask_progress_logits, etg_decision_logits
            nonlocal public_context
            if progress_logits is not None:
                return
            hidden_states = module_output[0]
            if hidden_states.ndim != 3 or hidden_states.shape[1] != prompt_length:
                return
            if hidden_states.shape[0] % prompt_batch_size != 0:
                raise RuntimeError(
                    f"Qwen generation expanded the prefill batch incompatibly: prompt={prompt_batch_size}, hidden={hidden_states.shape[0]}"
                )
            expansion = hidden_states.shape[0] // prompt_batch_size
            aligned_input_ids = input_ids.repeat_interleave(expansion, dim=0)
            progress_hidden = self._extract_progress_hidden(
                hidden_states, aligned_input_ids
            )
            expanded_progress = self.progress_head(progress_hidden)
            progress_logits = expanded_progress.reshape(
                prompt_batch_size, expansion, *expanded_progress.shape[1:]
            )[:, 0]
            if self.use_causal_etg_decision:
                expanded_etg = self._causal_etg_logits_from_final_progress(
                    hidden_states, aligned_input_ids
                )
                etg_decision_logits = expanded_etg.reshape(
                    prompt_batch_size, expansion, len(self.etg_decision_names)
                )[:, 0]
            done_hidden = self._done_hidden_if_present(hidden_states, aligned_input_ids)
            if planner_protocol_id is not None:
                causal_protocol = bool(torch.all(planner_protocol_id.eq(6)).item())
                if causal_protocol != (done_hidden is not None):
                    raise ValueError(
                        "Generation protocol id and completion-token prompt contract disagree"
                    )
            if self.success_head is not None:
                expanded_done = self.success_head(
                    progress_hidden if done_hidden is None else done_hidden
                ).squeeze(-1)
                done_success_component_logits = expanded_done.reshape(
                    prompt_batch_size, expansion, *expanded_done.shape[1:]
                )[:, 0]
                done_logits = done_success_component_logits
            if done_hidden is not None and self.success_head is not None:
                expanded_conditioned_progress = self.progress_head(done_hidden)
                conditioned_subtask_progress_logits = (
                    expanded_conditioned_progress.reshape(
                        prompt_batch_size,
                        expansion,
                        *expanded_conditioned_progress.shape[1:],
                    )[:, 0]
                )
            base_hidden = hidden_states.reshape(
                prompt_batch_size,
                expansion,
                hidden_states.shape[1],
                hidden_states.shape[2],
            )[:, 0]
            if return_public_context:
                public_context = self._build_public_context(
                    base_hidden, input_ids, instruction_context_mask
                )

        capture_handle = self.model.model.register_forward_hook(capture_prefill_hidden)
        try:
            with position_context:
                generated = self.generate(*args, **kwargs)
        finally:
            capture_handle.remove()
        if progress_logits is None or (
            self.success_head is not None and done_logits is None
        ):
            raise RuntimeError(
                "Qwen generation completed without exposing a prompt prefill; cannot compute aligned progress without a duplicate forward"
            )
        sequences = (
            generated
            if torch.is_tensor(generated)
            else getattr(generated, "sequences", None)
        )
        if sequences is None:
            raise TypeError(
                "Qwen generation returned neither a token tensor nor an object containing .sequences"
            )
        if shared_done_processor is not None:
            if shared_done_processor.force_call_count != 1:
                raise RuntimeError(
                    f"Generation ended without exactly one shared done decision; force_calls={shared_done_processor.force_call_count}"
                )
            if self.use_joint_done_log_opinion_pool:
                done_logits = shared_done_processor.joint_done_logits
                done_success_component_logits = (
                    shared_done_processor.success_component_logits
                )
                done_language_component_logits = (
                    shared_done_processor.language_component_logits
                )
                if (
                    done_logits is None
                    or done_success_component_logits is None
                    or done_language_component_logits is None
                ):
                    raise RuntimeError(
                        "Joint done processor did not retain its pooled evidence"
                    )
            boolean_position = prompt_length + shared_done_processor.boolean_offset
            if (
                sequences.shape[0] != prompt_batch_size
                or sequences.shape[1] <= boolean_position
            ):
                raise RuntimeError(
                    "Generated sequence does not contain the shared done boolean"
                )
            expected_boolean = torch.where(
                done_logits[:, 0].ge(0),
                done_logits.new_full(
                    (prompt_batch_size,),
                    shared_done_processor.true_token_id,
                    dtype=torch.long,
                ),
                done_logits.new_full(
                    (prompt_batch_size,),
                    shared_done_processor.false_token_id,
                    dtype=torch.long,
                ),
            )
            if not torch.equal(
                sequences[:, boolean_position],
                expected_boolean.to(device=sequences.device),
            ):
                raise RuntimeError(
                    "Rendered JSON done diverged from the shared completion decision"
                )
        return SubtaskGenerationOutput(
            sequences=sequences,
            progress_logits=progress_logits,
            done_logits=done_logits,
            done_success_component_logits=done_success_component_logits,
            done_language_component_logits=done_language_component_logits,
            conditioned_subtask_progress_logits=conditioned_subtask_progress_logits,
            etg_decision_logits=etg_decision_logits,
            public_context=public_context,
        )

    def encode_generated_subtask(
        self,
        sequences: torch.LongTensor,
        *,
        input_ids: torch.LongTensor,
        instruction_context_mask: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        robot_states: Optional[torch.Tensor] = None,
        robot_state_mask: Optional[torch.Tensor] = None,
    ) -> SubtaskPublicContext:
        """Encode an explicitly decoded subtask into native hidden space.

        This second pass is deliberately opt-in and belongs only on the
        low-frequency asynchronous decode path.  It returns contextual final
        layer states for tokens between ``<|instruction_token|>`` and
        ``<|plan_token|>``; the high-frequency progress path never pays for it.
        """
        if sequences.ndim != 2 or input_ids.ndim != 2:
            raise ValueError("sequences and input_ids must both be [batch, seq]")
        if sequences.shape[0] != input_ids.shape[0]:
            raise ValueError("Generated and prompt batch sizes do not match")
        prompt_length = input_ids.shape[1]
        if sequences.shape[1] <= prompt_length:
            raise ValueError("Generated sequences contain no decoded tokens")
        if not torch.equal(sequences[:, :prompt_length], input_ids):
            raise ValueError(
                "Generated sequences must retain the complete prompt prefix"
            )
        subtask_mask = torch.zeros_like(sequences, dtype=torch.bool)
        for batch_idx in range(sequences.shape[0]):
            generated_ids = sequences[batch_idx, prompt_length:]
            instruction_positions = torch.nonzero(
                generated_ids.eq(self.instruction_token_id), as_tuple=False
            ).flatten()
            plan_positions = torch.nonzero(
                generated_ids.eq(self.plan_token_id), as_tuple=False
            ).flatten()
            if instruction_positions.numel() != 1:
                raise ValueError(
                    "Decoded output must contain exactly one instruction marker"
                )
            instruction_position = int(instruction_positions.item())
            following_plan = plan_positions[plan_positions.gt(instruction_position)]
            if following_plan.numel() != 1:
                raise ValueError(
                    "Decoded output must contain exactly one following plan marker"
                )
            start = prompt_length + instruction_position + 1
            end = prompt_length + int(following_plan.item())
            if start >= end:
                raise ValueError("Decoded subtask payload is empty")
            subtask_mask[batch_idx, start:end] = True
        if attention_mask is None:
            full_attention_mask = torch.ones_like(sequences, dtype=torch.long)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("Prompt attention_mask does not align with input_ids")
            generated_attention = torch.ones(
                (attention_mask.shape[0], sequences.shape[1] - prompt_length),
                device=attention_mask.device,
                dtype=attention_mask.dtype,
            )
            full_attention_mask = torch.cat(
                [attention_mask, generated_attention], dim=1
            )
        full_instruction_mask = torch.zeros_like(sequences, dtype=torch.bool)
        if instruction_context_mask.shape != input_ids.shape:
            raise ValueError(
                "instruction_context_mask does not align with prompt input_ids"
            )
        full_instruction_mask[:, :prompt_length] = instruction_context_mask.bool()
        if self.use_robot_state:
            inputs_embeds = self._build_state_aware_inputs_embeds(
                sequences, robot_states, robot_state_mask
            )
            backbone_input_ids = None
        else:
            inputs_embeds = None
            backbone_input_ids = sequences
        backbone_outputs = self.model.model(
            input_ids=backbone_input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_cache=False,
        )
        return self._build_public_context(
            backbone_outputs[0],
            sequences,
            full_instruction_mask,
            subtask_token_mask=subtask_mask,
        )

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.model.prepare_inputs_for_generation(*args, **kwargs)

    def floating_point_ops(self, input_dict, exclude_embeddings: bool = True) -> int:
        """Skip Transformers' inapplicable FLOPs estimator for nested batches."""
        return 0

    def normalize_robot_states(self, states: torch.Tensor) -> torch.Tensor:
        """Apply the checkpointed robot-state preprocessing contract.

        ``tmd_zscore_clamp`` is intentionally byte-for-byte equivalent to
        Policy's ``SingleFieldLinearNormalizer`` z-score path:
        ``(x - mean) / (std + 1e-8)`` followed by ``clamp(-5, 5)`` for the
        configured defaults.  Projection and injection remain in Monitor's
        native 2560-dimensional stream.
        """
        if not self.use_robot_state:
            raise ValueError("Robot-state normalization is disabled")
        states = states.to(dtype=torch.float32)
        mean = self.robot_state_mean.to(device=states.device, dtype=states.dtype)
        std = self.robot_state_std.to(device=states.device, dtype=states.dtype)
        if self.robot_state_normalization == "tmd_zscore_clamp":
            normalized = (states - mean) / (std + self.robot_state_norm_epsilon)
            return normalized.clamp(
                min=-self.robot_state_clip_value, max=self.robot_state_clip_value
            )
        return (states - mean) / std.clamp_min(1e-06)

    def _build_state_aware_inputs_embeds(
        self,
        input_ids: torch.LongTensor,
        robot_states: Optional[torch.Tensor],
        robot_state_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Replace each state marker with its frame-aligned numeric embedding."""
        if not self.use_robot_state:
            if robot_states is not None or robot_state_mask is not None:
                raise ValueError("State tensors were passed to a state-free checkpoint")
            return self.get_input_embeddings()(input_ids)
        if robot_states is None or robot_state_mask is None:
            raise ValueError(
                "State-aware SubtaskRBM requires robot_states and robot_state_mask"
            )
        if (
            robot_states.ndim != 3
            or robot_states.shape[0] != input_ids.shape[0]
            or robot_states.shape[2] != ROBOT_STATE_DIM
            or (robot_states.shape[1] > MAX_ROBOT_STATE_FRAMES)
        ):
            raise ValueError(
                f"robot_states must have shape [batch, 1..8, 14], got {tuple(robot_states.shape)}"
            )
        if robot_state_mask.shape != robot_states.shape[:2]:
            raise ValueError(
                f"robot_state_mask must align with robot_states; got {tuple(robot_state_mask.shape)} and {tuple(robot_states.shape)}"
            )
        if not torch.isfinite(robot_states).all():
            raise ValueError("robot_states contains non-finite values")
        inputs_embeds = self.get_input_embeddings()(input_ids).clone()
        states = robot_states.to(device=inputs_embeds.device, dtype=torch.float32)
        normalized = self.normalize_robot_states(states)
        projected = self.state_projector(
            normalized.to(dtype=next(self.state_projector.parameters()).dtype)
        ).to(dtype=inputs_embeds.dtype)
        gate = torch.sigmoid(self.state_gate).to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype
        )
        for batch_idx in range(input_ids.shape[0]):
            positions = torch.nonzero(
                input_ids[batch_idx].eq(self.robot_state_token_id), as_tuple=False
            ).flatten()
            valid_count = int(
                robot_state_mask[batch_idx].to(dtype=torch.long).sum().item()
            )
            if not 1 <= valid_count <= MAX_ROBOT_STATE_FRAMES:
                raise ValueError(
                    "Every state-aware sample requires one to eight states"
                )
            if positions.numel() != valid_count:
                raise ValueError(
                    f"Robot-state token/value count mismatch for sample {batch_idx}: tokens={positions.numel()}, states={valid_count}"
                )
            expected_mask = torch.arange(
                robot_state_mask.shape[1], device=robot_state_mask.device
            ).lt(valid_count)
            if not torch.equal(robot_state_mask[batch_idx].bool(), expected_mask):
                raise ValueError("robot_state_mask must be a contiguous causal prefix")
            inputs_embeds[batch_idx, positions] = (
                inputs_embeds[batch_idx, positions]
                + gate * projected[batch_idx, :valid_count]
            )
        return inputs_embeds

    def _extract_progress_hidden(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        per_sample = []
        counts = []
        for batch_idx in range(input_ids.shape[0]):
            positions = torch.nonzero(
                input_ids[batch_idx] == self.progress_token_id, as_tuple=False
            ).flatten()
            if not 1 <= positions.numel() <= 8:
                raise ValueError(
                    f"Expected one to eight <|prog_token|> tokens for sample {batch_idx}, got {positions.numel()}"
                )
            per_sample.append(hidden_states[batch_idx, positions, :])
            counts.append(int(positions.numel()))
        max_count = max(counts)
        padded = []
        for values in per_sample:
            if values.shape[0] < max_count:
                values = torch.cat(
                    [
                        values,
                        values.new_zeros(
                            (max_count - values.shape[0], values.shape[1])
                        ),
                    ],
                    dim=0,
                )
            padded.append(values)
        return torch.stack(padded, dim=0)

    def _causal_etg_logits_from_final_progress(
        self, hidden_states: torch.Tensor, input_ids: torch.LongTensor
    ) -> torch.Tensor:
        """Score keep/change/complete from the history-blind final RTG state.

        The final progress token precedes completed-language memory in the
        Cortex prompt.  Selecting only the three tied LM rows therefore adds
        no new classifier and prevents the ETG decision from reading the
        completed-memory count shortcut.
        """
        if hidden_states.shape[:2] != input_ids.shape:
            raise ValueError(
                "Causal ETG readout requires aligned hidden states and input ids"
            )
        progress_mask = input_ids.eq(self.progress_token_id)
        counts = progress_mask.sum(dim=1)
        if torch.any(counts.lt(1)) or torch.any(counts.gt(8)):
            raise ValueError(
                f"Causal ETG readout requires one to eight progress tokens per row; got {counts.tolist()}"
            )
        positions = (
            torch.arange(input_ids.shape[1], device=input_ids.device)
            .unsqueeze(0)
            .expand_as(input_ids)
        )
        final_positions = positions.masked_fill(~progress_mask, -1).amax(dim=1)
        rows = torch.arange(input_ids.shape[0], device=hidden_states.device)
        visual_hidden = hidden_states[rows, final_positions]
        lm_head = self.model.lm_head
        candidate_ids = torch.tensor(
            self.etg_decision_token_ids, device=lm_head.weight.device, dtype=torch.long
        )
        candidate_weights = F.embedding(candidate_ids, lm_head.weight)
        logits = torch.einsum(
            "bd,kd->bk", visual_hidden.float(), candidate_weights.float()
        )
        if getattr(lm_head, "bias", None) is not None:
            logits = logits + lm_head.bias[candidate_ids].float()
        return logits

    def _adjacent_subtask_logits_from_final_progress(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor,
        current_token_ids: torch.LongTensor,
        next_token_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """Compare adjacent lexical targets at V22's history-blind readout.

        The final ``<|prog_token|>`` occurs after the current image and before
        completed-language history.  Candidate LM-head rows are detached so
        this auxiliary cannot win by moving the lexical prototypes; gradients
        must improve the causal visual/task representation instead.
        """
        if hidden_states.shape[:2] != input_ids.shape:
            raise ValueError(
                "Adjacent-subtask contrastive readout requires aligned hidden states and input ids"
            )
        batch_size = input_ids.shape[0]
        if current_token_ids.shape != (batch_size,) or next_token_ids.shape != (
            batch_size,
        ):
            raise ValueError(
                "Adjacent-subtask candidate ids must have one value per row"
            )
        progress_mask = input_ids.eq(self.progress_token_id)
        counts = progress_mask.sum(dim=1)
        if torch.any(counts.lt(1)) or torch.any(counts.gt(8)):
            raise ValueError(
                f"Adjacent-subtask readout requires one to eight progress tokens per row; got {counts.tolist()}"
            )
        positions = (
            torch.arange(input_ids.shape[1], device=input_ids.device)
            .unsqueeze(0)
            .expand_as(input_ids)
        )
        final_positions = positions.masked_fill(~progress_mask, -1).amax(dim=1)
        rows = torch.arange(batch_size, device=hidden_states.device)
        visual_hidden = hidden_states[rows, final_positions]
        lm_head = self.model.lm_head
        candidate_ids = torch.stack([current_token_ids, next_token_ids], dim=1).to(
            device=lm_head.weight.device, dtype=torch.long
        )
        if torch.any(candidate_ids.lt(0)) or torch.any(
            candidate_ids.ge(lm_head.weight.shape[0])
        ):
            raise ValueError("Adjacent-subtask candidate token id is invalid")
        candidate_weights = F.embedding(candidate_ids, lm_head.weight).detach()
        logits = torch.einsum(
            "bd,bkd->bk", visual_hidden.float(), candidate_weights.float()
        )
        if getattr(lm_head, "bias", None) is not None:
            candidate_bias = (
                F.embedding(candidate_ids, lm_head.bias.unsqueeze(1))
                .squeeze(-1)
                .detach()
            )
            logits = logits + candidate_bias.float()
        return logits

    def _done_hidden_if_present(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Return one subtask-conditioned completion state per sample.

        Its exact serialized location is part of the saved prompt contract.
        Historical checkpoints place it in the user completion query. A
        subtask-only dense planner may instead place it as the final assistant
        prefill token, making this same hidden state both the numeric completion
        readout and the causal predictor of the first subtask JSON token.
        """
        if hidden_states.shape[:2] != input_ids.shape:
            raise ValueError(
                "Completion readout requires hidden states aligned with input_ids"
            )
        token_mask = input_ids.eq(self.done_token_id)
        counts = token_mask.sum(dim=1)
        if torch.all(counts.eq(0)):
            return None
        if not torch.all(counts.eq(1)):
            raise ValueError(
                f"Completion-token batches must contain exactly one marker per sample or none; got {counts.tolist()}"
            )
        positions = token_mask.to(dtype=torch.long).argmax(dim=1)
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        return hidden_states[rows, positions].unsqueeze(1)

    def _language_done_log_odds(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor,
        done_target_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """Score the teacher-forced JSON boolean at its causal predecessor.

        This projects only the tied ``true`` and ``false`` vocabulary rows,
        avoiding a full-vocabulary allocation.  The returned margin is
        ``logit(true) - logit(false)`` with shape ``[batch, 1]``.
        """
        if hidden_states.shape[:2] != input_ids.shape:
            raise ValueError("Language done scoring requires hidden/input alignment")
        if done_target_mask.shape != input_ids.shape:
            raise ValueError("Language done target mask does not align with input_ids")
        done_target_mask = done_target_mask.to(
            device=input_ids.device, dtype=torch.bool
        )
        counts = done_target_mask.sum(dim=1)
        if not torch.all(counts.eq(1)):
            raise ValueError(
                f"Joint done requires exactly one JSON boolean target per row; got {counts.tolist()}"
            )
        target_positions = done_target_mask.to(dtype=torch.long).argmax(dim=1)
        if torch.any(target_positions.lt(1)):
            raise ValueError("JSON boolean has no causal predecessor token")
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        target_ids = input_ids[rows, target_positions]
        valid_target_ids = target_ids.eq(self.true_token_id) | target_ids.eq(
            self.false_token_id
        )
        if not torch.all(valid_target_ids):
            raise ValueError(
                "Joint done mask selected a token other than JSON true/false"
            )
        predictor_hidden = hidden_states[rows, target_positions - 1]
        lm_head = self.model.lm_head
        pair_ids = torch.tensor(
            [self.false_token_id, self.true_token_id],
            device=lm_head.weight.device,
            dtype=torch.long,
        )
        pair_weight = lm_head.weight.index_select(0, pair_ids)
        pair_bias = None
        if getattr(lm_head, "bias", None) is not None:
            pair_bias = lm_head.bias.index_select(0, pair_ids)
        pair_logits = F.linear(predictor_hidden, pair_weight, pair_bias)
        return (pair_logits[:, 1] - pair_logits[:, 0]).unsqueeze(1)

    def _visual_subtask_grounding_hidden_if_present(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Select one causal visual/task state before symbolic history."""
        if not self.use_visual_subtask_grounding_token:
            return None
        if hidden_states.shape[:2] != input_ids.shape:
            raise ValueError(
                "Visual-subtask grounding requires hidden states aligned with input_ids"
            )
        token_mask = input_ids.eq(self.visual_subtask_ground_token_id)
        counts = token_mask.sum(dim=1)
        if not torch.all(counts.eq(1)):
            raise ValueError(
                f"Visual-subtask grounding batches require exactly one marker per sample; got {counts.tolist()}"
            )
        positions = token_mask.to(dtype=torch.long).argmax(dim=1)
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        return hidden_states[rows, positions]

    def _visual_subtask_target_embedding(
        self, labels: torch.Tensor, target_mask: torch.Tensor
    ) -> torch.Tensor:
        """Average detached lexical embeddings for each target subtask."""
        if labels.shape != target_mask.shape:
            raise ValueError(
                "Visual-subtask target mask must align with assistant labels"
            )
        target_mask = target_mask.to(device=labels.device, dtype=torch.bool)
        counts = target_mask.sum(dim=1)
        if torch.any(counts.lt(1)):
            raise ValueError(
                "Every visual-subtask alignment row needs target subtask tokens"
            )
        embedding_weight = self.get_input_embeddings().weight.detach()
        targets = []
        for batch_idx in range(labels.shape[0]):
            token_ids = labels[batch_idx, target_mask[batch_idx]]
            if torch.any(token_ids.lt(0)):
                raise ValueError("Visual-subtask target mask selected an ignored label")
            targets.append(F.embedding(token_ids, embedding_weight).mean(dim=0))
        return torch.stack(targets, dim=0).detach()

    @staticmethod
    def _last_token_mask(
        token_mask: torch.Tensor, *, field_name: str
    ) -> torch.BoolTensor:
        return SubtaskRBM._last_n_token_mask(token_mask, count=1, field_name=field_name)

    @staticmethod
    def _last_n_token_mask(
        token_mask: torch.Tensor, *, count: int, field_name: str
    ) -> torch.BoolTensor:
        if token_mask.ndim != 2:
            raise ValueError(f"{field_name} mask must be [batch, sequence]")
        if count < 1:
            raise ValueError(f"{field_name} selection count must be positive")
        token_mask = token_mask.bool()
        counts = token_mask.sum(dim=-1)
        if torch.any(counts.lt(count)):
            raise ValueError(
                f"Every sample requires at least {count} {field_name} tokens"
            )
        result = torch.zeros_like(token_mask)
        for batch_idx in range(token_mask.shape[0]):
            positions = torch.nonzero(token_mask[batch_idx], as_tuple=False).flatten()
            result[batch_idx, positions[-count:]] = True
        return result

    @staticmethod
    def _pack_hidden_states(
        hidden_states: torch.Tensor,
        selection_mask: torch.Tensor,
        *,
        field_name: str,
        allow_empty: bool = False,
    ) -> NativeHiddenState:
        if selection_mask.shape != hidden_states.shape[:2]:
            raise ValueError(
                f"{field_name} mask shape {tuple(selection_mask.shape)} does not align with hidden states {tuple(hidden_states.shape[:2])}"
            )
        selection_mask = selection_mask.to(
            device=hidden_states.device, dtype=torch.bool
        )
        counts = selection_mask.sum(dim=-1)
        if not allow_empty and torch.any(counts.lt(1)):
            raise ValueError(
                f"Every sample requires at least one {field_name} hidden state"
            )
        max_count = int(counts.max().item()) if counts.numel() else 0
        if max_count == 0:
            return NativeHiddenState(
                hidden_states=hidden_states.new_zeros(
                    (hidden_states.shape[0], 0, hidden_states.shape[-1])
                ),
                attention_mask=torch.zeros(
                    (hidden_states.shape[0], 0),
                    device=hidden_states.device,
                    dtype=torch.bool,
                ),
            )
        packed = hidden_states.new_zeros(
            (hidden_states.shape[0], max_count, hidden_states.shape[-1])
        )
        packed_mask = torch.zeros(
            (hidden_states.shape[0], max_count),
            device=hidden_states.device,
            dtype=torch.bool,
        )
        for batch_idx in range(hidden_states.shape[0]):
            values = hidden_states[batch_idx, selection_mask[batch_idx]]
            count = int(values.shape[0])
            if count:
                packed[batch_idx, :count] = values
                packed_mask[batch_idx, :count] = True
        return NativeHiddenState(hidden_states=packed, attention_mask=packed_mask)

    def _build_public_context(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        instruction_context_mask: torch.Tensor,
        *,
        subtask_token_mask: Optional[torch.Tensor] = None,
    ) -> SubtaskPublicContext:
        if instruction_context_mask is None:
            raise ValueError(
                "The public hidden-state interface requires instruction_context_mask from SubtaskRBMBatchCollator"
            )
        instruction = self._pack_hidden_states(
            hidden_states, instruction_context_mask, field_name="instruction"
        )
        progress_mask = self._last_token_mask(
            input_ids.eq(self.progress_token_id), field_name="progress"
        )
        current_progress = self._pack_hidden_states(
            hidden_states, progress_mask, field_name="current progress"
        )
        if self.use_robot_state:
            state_mask = self._last_n_token_mask(
                input_ids.eq(self.robot_state_token_id),
                count=getattr(self, "robot_state_public_history_frames", 1),
                field_name="robot state",
            )
            current_state = self._pack_hidden_states(
                hidden_states, state_mask, field_name="current state"
            )
        else:
            current_state = self._pack_hidden_states(
                hidden_states,
                torch.zeros_like(input_ids, dtype=torch.bool),
                field_name="current state",
                allow_empty=True,
            )
        subtask = None
        if subtask_token_mask is not None:
            subtask = self._pack_hidden_states(
                hidden_states, subtask_token_mask, field_name="subtask"
            )
        return SubtaskPublicContext(
            instruction=instruction,
            current_progress=current_progress,
            current_state=current_state,
            subtask=subtask,
        )

    def _prepare_completed_history_visibility(
        self,
        *,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        history_token_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        image_grid_thw: Optional[torch.LongTensor],
        video_grid_thw: Optional[torch.LongTensor],
        observation_token_mask: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.LongTensor]]:
        """Hide completed-history keys without changing Qwen3-VL MRoPE.

        Qwen3-VL uses a two-dimensional ``attention_mask`` both for attention
        visibility and for valid-token selection inside ``get_rope_index``.
        The history intervention must affect only visibility.  Construct clean
        multimodal position ids first, then introduce the internal zeros used
        by FlashAttention/SDPA.  This remains one model forward.
        """
        visibility_token_mask = None
        for candidate in (history_token_mask, observation_token_mask):
            if candidate is None:
                continue
            candidate = candidate.to(dtype=torch.bool)
            visibility_token_mask = (
                candidate
                if visibility_token_mask is None
                else visibility_token_mask | candidate
            )
        if visibility_token_mask is None or not torch.any(visibility_token_mask):
            return (attention_mask, position_ids)
        if attention_mask is None:
            raise ValueError(
                "Completed-history visibility masking requires attention_mask"
            )
        if input_ids.ndim != 2 or attention_mask.ndim != 2:
            raise ValueError(
                "Completed-history visibility masking requires aligned 2-D input_ids and attention_mask"
            )
        if input_ids.shape != attention_mask.shape:
            raise ValueError(
                "Completed-history visibility attention_mask does not align with input_ids"
            )
        if visibility_token_mask.shape != input_ids.shape:
            raise ValueError("Visibility token mask does not align with input_ids")
        visibility_token_mask = visibility_token_mask.to(
            device=attention_mask.device, dtype=torch.bool
        )
        if torch.any(visibility_token_mask & ~attention_mask.bool()):
            raise ValueError("Visibility mask overlaps padding")
        clean_position_ids = position_ids
        if clean_position_ids is None:
            (clean_position_ids, _) = self.model.model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
            )
        visibility_mask = attention_mask.masked_fill(visibility_token_mask, 0)
        if torch.any(visibility_mask.sum(dim=-1).eq(0)):
            raise ValueError(
                "Completed-history visibility masking removed every token in a sequence"
            )
        return (visibility_mask, clean_position_ids)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        robot_states: Optional[torch.Tensor] = None,
        robot_state_mask: Optional[torch.Tensor] = None,
        instruction_context_mask: Optional[torch.Tensor] = None,
        return_public_context: bool = False,
        sample_type=None,
        planner_protocol_id: Optional[torch.Tensor] = None,
        visual_subtask_target_mask: Optional[torch.Tensor] = None,
        adjacent_subtask_current_token_id: Optional[torch.LongTensor] = None,
        adjacent_subtask_next_token_id: Optional[torch.LongTensor] = None,
        compact_done_token_mask: Optional[torch.BoolTensor] = None,
        completed_history_attention_token_mask: Optional[torch.BoolTensor] = None,
        observation_attention_token_mask: Optional[torch.BoolTensor] = None,
        timing_raw=None,
        **kwargs,
    ) -> SubtaskModelOutput:
        if input_ids is None:
            raise ValueError("input_ids is required")
        (attention_mask, position_ids) = self._prepare_completed_history_visibility(
            input_ids=input_ids,
            attention_mask=attention_mask,
            history_token_mask=completed_history_attention_token_mask,
            observation_token_mask=observation_attention_token_mask,
            position_ids=position_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
        )
        if self.use_robot_state:
            inputs_embeds = self._build_state_aware_inputs_embeds(
                input_ids, robot_states, robot_state_mask
            )
            backbone_input_ids = None
        else:
            if robot_states is not None or robot_state_mask is not None:
                raise ValueError("State tensors were passed to a state-free checkpoint")
            inputs_embeds = None
            backbone_input_ids = input_ids
        backbone_outputs = self.model.model(
            input_ids=backbone_input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            cache_position=cache_position,
            use_cache=False,
            **kwargs,
        )
        hidden_states = backbone_outputs[0]
        visual_subtask_grounding_hidden = (
            self._visual_subtask_grounding_hidden_if_present(hidden_states, input_ids)
        )
        visual_subtask_target_embedding = None
        if visual_subtask_target_mask is not None:
            if visual_subtask_grounding_hidden is None or labels is None:
                raise ValueError(
                    "Visual-subtask target masks require grounding tokens and labels"
                )
            visual_subtask_target_embedding = self._visual_subtask_target_embedding(
                labels, visual_subtask_target_mask
            )
        progress_hidden = self._extract_progress_hidden(hidden_states, input_ids)
        progress_logits = self.progress_head(progress_hidden)
        etg_decision_logits = (
            self._causal_etg_logits_from_final_progress(hidden_states, input_ids)
            if self.use_causal_etg_decision
            else None
        )
        adjacent_subtask_contrastive_logits = None
        adjacent_candidate_fields = (
            adjacent_subtask_current_token_id,
            adjacent_subtask_next_token_id,
        )
        if any((value is not None for value in adjacent_candidate_fields)):
            if not all((value is not None for value in adjacent_candidate_fields)):
                raise ValueError(
                    "Both adjacent-subtask candidate token tensors are required"
                )
            adjacent_subtask_contrastive_logits = (
                self._adjacent_subtask_logits_from_final_progress(
                    hidden_states,
                    input_ids,
                    adjacent_subtask_current_token_id,
                    adjacent_subtask_next_token_id,
                )
            )
        done_hidden = self._done_hidden_if_present(hidden_states, input_ids)
        if planner_protocol_id is not None:
            causal_protocol = bool(torch.all(planner_protocol_id.eq(6)).item())
            if causal_protocol != (done_hidden is not None):
                raise ValueError(
                    "causal_planner protocol id and <|done_token|> prompt contract must agree for the complete batch"
                )
        done_success_component_logits = (
            None
            if self.success_head is None
            else self.success_head(
                progress_hidden if done_hidden is None else done_hidden
            ).squeeze(-1)
        )
        done_language_component_logits = None
        if self.use_joint_done_log_opinion_pool:
            if labels is None or compact_done_token_mask is None:
                raise ValueError(
                    "Training joint done requires labels and the JSON boolean mask"
                )
            if done_success_component_logits is None:
                raise RuntimeError("Joint done was configured without success logits")
            done_language_component_logits = self._language_done_log_odds(
                hidden_states, input_ids, compact_done_token_mask
            )
            if (
                done_language_component_logits.shape
                != done_success_component_logits.shape
            ):
                raise RuntimeError(
                    f"Joint done components have incompatible shapes: success={tuple(done_success_component_logits.shape)}, language={tuple(done_language_component_logits.shape)}"
                )
            done_logits = 0.5 * (
                done_success_component_logits
                + done_language_component_logits.to(done_success_component_logits.dtype)
            )
        else:
            done_logits = done_success_component_logits
        conditioned_subtask_progress_logits = (
            None
            if done_hidden is None or self.success_head is None
            else self.progress_head(done_hidden)
        )
        public_context = (
            self._build_public_context(
                hidden_states, input_ids, instruction_context_mask
            )
            if return_public_context
            else None
        )
        lm_loss = None
        lm_token_correct = None
        lm_token_count = None
        lm_token_loss_map = None
        lm_token_prediction_map = None
        lm_token_correct_map = None
        action_logits = None
        action_full_vocab_valid = None
        if labels is not None:
            shift_hidden = hidden_states[:, :-1, :]
            shift_labels = labels[:, 1:]
            valid = shift_labels.ne(-100)
            valid_count = valid.sum()
            lm_token_loss_map = torch.zeros_like(shift_labels, dtype=torch.float32)
            lm_token_prediction_map = torch.full_like(shift_labels, -100)
            lm_token_correct_map = torch.zeros_like(shift_labels, dtype=torch.bool)
            if valid_count.item() == 0:
                lm_loss = hidden_states.sum() * 0.0
                lm_token_correct = torch.zeros((), device=hidden_states.device)
                lm_token_count = torch.zeros((), device=hidden_states.device)
            else:
                lm_logits = self.model.lm_head(shift_hidden[valid])
                targets = shift_labels[valid]
                token_losses = F.cross_entropy(
                    lm_logits.float(), targets, reduction="none"
                )
                predictions = lm_logits.argmax(dim=-1)
                token_correct = predictions.eq(targets)
                lm_loss = token_losses.mean()
                lm_token_correct = token_correct.sum().detach()
                lm_token_count = valid_count.detach()
                lm_token_loss_map = lm_token_loss_map.masked_scatter(
                    valid, token_losses
                )
                lm_token_prediction_map = lm_token_prediction_map.masked_scatter(
                    valid, predictions
                )
                lm_token_correct_map = lm_token_correct_map.masked_scatter(
                    valid, token_correct
                )
                actionless_protocol = bool(
                    planner_protocol_id is not None
                    and (
                        torch.all(planner_protocol_id.eq(1)).item()
                        or torch.all(planner_protocol_id.eq(3)).item()
                        or torch.all(planner_protocol_id.eq(4)).item()
                        or torch.all(planner_protocol_id.eq(5)).item()
                        or torch.all(planner_protocol_id.eq(6)).item()
                    )
                )
                if not actionless_protocol:
                    first_valid_position = valid.to(dtype=torch.int64).argmax(dim=-1)
                    valid_coordinates = torch.nonzero(valid, as_tuple=False)
                    action_flat_mask = valid_coordinates[:, 1].eq(
                        first_valid_position[valid_coordinates[:, 0]]
                    )
                    action_targets = targets[action_flat_mask]
                    valid_action_target = torch.zeros_like(
                        action_targets, dtype=torch.bool
                    )
                    for action_token_id in self.action_token_ids:
                        valid_action_target |= action_targets.eq(action_token_id)
                    if action_flat_mask.sum().item() != input_ids.shape[
                        0
                    ] or not torch.all(valid_action_target):
                        raise ValueError(
                            "Expected the first supervised assistant token in every sample to be an atomic keep/advance/rollback action"
                        )
                    action_full_logits = lm_logits[action_flat_mask]
                    action_logits = action_full_logits[:, self.action_token_ids]
                    action_full_predictions = predictions[action_flat_mask]
                    action_full_vocab_valid = torch.zeros_like(
                        action_full_predictions, dtype=torch.bool
                    )
                    for action_token_id in self.action_token_ids:
                        action_full_vocab_valid |= action_full_predictions.eq(
                            action_token_id
                        )
                    action_full_vocab_valid = action_full_vocab_valid.detach()
        else:
            actionless_protocol = bool(
                planner_protocol_id is not None
                and (
                    torch.all(planner_protocol_id.eq(1)).item()
                    or torch.all(planner_protocol_id.eq(3)).item()
                    or torch.all(planner_protocol_id.eq(4)).item()
                    or torch.all(planner_protocol_id.eq(5)).item()
                    or torch.all(planner_protocol_id.eq(6)).item()
                )
            )
            if actionless_protocol:
                action_logits = None
                action_full_vocab_valid = None
            elif attention_mask is None:
                last_positions = torch.full(
                    (input_ids.shape[0],),
                    input_ids.shape[1] - 1,
                    dtype=torch.long,
                    device=hidden_states.device,
                )
            elif not actionless_protocol:
                sequence_positions = torch.arange(
                    attention_mask.shape[1], device=hidden_states.device
                ).unsqueeze(0)
                last_positions = sequence_positions.masked_fill(
                    ~attention_mask.to(dtype=torch.bool), -1
                ).amax(dim=1)
                if torch.any(last_positions.lt(0)):
                    raise ValueError(
                        "Every inference prompt must contain at least one unmasked token"
                    )
            if not actionless_protocol:
                batch_positions = torch.arange(
                    input_ids.shape[0], device=hidden_states.device
                )
                planner_hidden = hidden_states[batch_positions, last_positions]
                next_token_logits = self.model.lm_head(planner_hidden)
                action_logits = next_token_logits[:, self.action_token_ids]
                action_full_predictions = next_token_logits.argmax(dim=-1)
                action_full_vocab_valid = torch.zeros_like(
                    action_full_predictions, dtype=torch.bool
                )
                for action_token_id in self.action_token_ids:
                    action_full_vocab_valid |= action_full_predictions.eq(
                        action_token_id
                    )
                action_full_vocab_valid = action_full_vocab_valid.detach()
        return SubtaskModelOutput(
            progress_logits=progress_logits,
            done_logits=done_logits,
            done_success_component_logits=done_success_component_logits,
            done_language_component_logits=done_language_component_logits,
            conditioned_subtask_progress_logits=conditioned_subtask_progress_logits,
            lm_loss=lm_loss,
            lm_token_correct=lm_token_correct,
            lm_token_count=lm_token_count,
            lm_token_loss_map=lm_token_loss_map,
            lm_token_prediction_map=lm_token_prediction_map,
            lm_token_correct_map=lm_token_correct_map,
            action_logits=action_logits,
            action_full_vocab_valid=action_full_vocab_valid,
            visual_subtask_grounding_hidden=visual_subtask_grounding_hidden,
            visual_subtask_target_embedding=visual_subtask_target_embedding,
            adjacent_subtask_contrastive_logits=adjacent_subtask_contrastive_logits,
            etg_decision_logits=etg_decision_logits,
            public_context=public_context,
        )
