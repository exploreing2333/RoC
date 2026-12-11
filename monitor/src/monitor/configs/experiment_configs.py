from __future__ import annotations
from transformers import PretrainedConfig
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class ModelConfig(PretrainedConfig):
    """Config for model settings"""

    preserve_masked_generation_positions: bool = field(default=False)
    base_model_id: str = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    model_type: str = field(default="default")
    torch_dtype: str = field(default="bfloat16")
    trust_remote_code: bool = field(default=True)
    train_vision_encoder: bool = field(
        default=False, metadata={"help": "Whether to train the vision encoder"}
    )
    train_language_model: bool = field(
        default=True, metadata={"help": "Whether to train the language model"}
    )
    train_progress_head: bool = field(
        default=False,
        metadata={"help": "Whether to train the progress prediction head"},
    )
    train_preference_head: bool = field(
        default=False,
        metadata={"help": "Whether to train the preference prediction head"},
    )
    train_success_head: bool = field(
        default=False, metadata={"help": "Whether to train the success prediction head"}
    )
    use_success_head: bool = field(
        default=True,
        metadata={
            "help": "Whether SubtaskRBM instantiates the legacy Monitor numeric success head. Disable it when joint language JSON is the sole done output."
        },
    )
    use_numeric_done_as_language_token: bool = field(
        default=False,
        metadata={
            "help": "Use the Monitor success logit as the sole done prediction: mask the joint-JSON boolean from language NTP training and force that same boolean during autoregressive generation so the following subtask tokens condition on the deployed done."
        },
    )
    use_joint_done_log_opinion_pool: bool = field(
        default=False,
        metadata={
            "help": "Produce one completion decision by equally pooling the Monitor success log-odds and the autoregressive JSON true/false log-odds. The pooled logit receives the sole done loss and renders the sole JSON boolean before subtask tokens."
        },
    )
    use_causal_etg_decision: bool = field(
        default=False,
        metadata={
            "help": "Read one keep/change/complete ETG decision directly from the final causal progress token with the tied language-model embeddings. This replaces, rather than supplements, the legacy numeric success head for Cortex recurrent planning."
        },
    )
    causal_etg_binary_advance: bool = field(
        default=False,
        metadata={
            "help": "Collapse the causal ETG readout to keep/advance. The final progress token decides only whether the supplied current subtask has finished; generated current_subtask text then selects either the next semantic event or task_completed."
        },
    )
    average_temporal_patches: bool = field(
        default=False,
        metadata={
            "help": "If True, average all tokens within each temporal patch group for progress prediction. If False, use the last token (boundary) of each temporal patch group."
        },
    )
    frame_pooling: str = field(
        default="mean",
        metadata={
            "help": "How to pool vision tokens into a per-frame embedding for progress/success heads in multi-image mode. Options: 'mean' (average over patch tokens), 'boundary' (use last patch token), 'attention' (learned attention pooling)."
        },
    )
    frame_pooling_attn_temperature: float = field(
        default=1.0,
        metadata={
            "help": "Softmax temperature for attention pooling over patch tokens (only used when frame_pooling='attention')."
        },
    )
    use_per_frame_progress_token: bool = field(
        default=False,
        metadata={
            "help": "If True, add a <|prog_token|> after each frame and use those token embeddings for per-frame progress prediction. Requires use_multi_image=True."
        },
    )
    use_multi_image: bool = field(
        default=False,
        metadata={
            "help": "If True, feed frames as a list of images instead of converting to video (avoids encoding overhead). If False, detect automatically based on number of vision_start tokens in the sequence."
        },
    )
    use_peft: bool = field(
        default=False, metadata={"help": "Whether to use PEFT/LoRA or train full model"}
    )
    peft_vision_encoder: bool = field(
        default=False, metadata={"help": "Whether to attach LoRA to the vision encoder"}
    )
    quantization: bool = field(
        default=False, metadata={"help": "Whether to use bitsandbytes for quantization"}
    )
    use_unsloth: bool = field(
        default=False,
        metadata={"help": "Whether to use unsloth for faster vision model training"},
    )
    progress_loss_type: str = field(
        default="l2",
        metadata={"help": "Type of progress loss: 'l1', 'l2', or 'discrete'"},
    )
    progress_discrete_bins: Optional[int] = field(
        default=None,
        metadata={
            "help": "Number of discrete bins for progress when using discrete loss (None for continuous)"
        },
    )
    use_robot_state: bool = field(
        default=False,
        metadata={
            "help": "Inject one projected robot-state token after every causal image"
        },
    )
    robot_state_schema: str = field(
        default="joint_target_v1",
        metadata={"help": "Versioned semantic contract for the robot state vector"},
    )
    robot_state_dim: int = field(default=14)
    robot_state_mean: List[float] = field(default_factory=list)
    robot_state_std: List[float] = field(default_factory=list)
    robot_state_normalization: str = field(
        default="legacy_zscore",
        metadata={
            "help": "Robot-state preprocessing contract. 'legacy_zscore' keeps the original Monitor denominator clamp; 'tmd_zscore_clamp' uses (x-mean)/(std+epsilon) followed by a symmetric clamp."
        },
    )
    robot_state_norm_epsilon: float = field(
        default=1e-08,
        metadata={"help": "Epsilon added to TMD z-score standard deviations"},
    )
    robot_state_clip_value: float = field(
        default=5.0,
        metadata={"help": "Symmetric absolute clamp used by tmd_zscore_clamp"},
    )
    robot_state_gate_init: float = field(
        default=-3.0, metadata={"help": "Initial logit for the gated state residual"}
    )
    robot_state_dropout: float = field(
        default=0.0,
        metadata={
            "help": "Training-only state dropout; zero preserves the deployment input contract"
        },
    )
    robot_state_public_history_frames: int = field(
        default=1,
        metadata={
            "help": "Number of trailing frame-aligned robot-state hidden states exported to downstream consumers. Existing checkpoints use 1; preprogress exports the current state plus three history states."
        },
    )
    use_visual_subtask_grounding_token: bool = field(
        default=False,
        metadata={
            "help": "Insert one causal visual-state token before symbolic planner history. Its hidden state can be aligned to the target subtask without seeing completed-language memory."
        },
    )
    rewind: Optional[Dict[str, Any]] = field(default=None)

    def __post_init__(self):
        if self.rewind is not None:
            raise ValueError(
                "The monitor package supports the event-gated subtask architecture only"
            )


@dataclass
class PEFTConfig:
    """Config for PEFT/LoRA settings"""

    r: int = field(default=32)
    lora_alpha: int = field(default=64)
    lora_dropout: float = field(default=0.05)
    bias: str = field(default="none")
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    peft_vision_encoder: bool = field(
        default=False, metadata={"help": "Whether to attach LoRA to the vision encoder"}
    )


@dataclass
class LossConfig:
    """Config for loss computation settings"""

    success_positive_weight: float = field(
        default=1.0,
        metadata={
            "help": "Positive class weight for BCEWithLogits loss in success prediction (pos_weight)."
        },
    )
    predict_last_frame_progress: bool = field(
        default=False,
        metadata={
            "help": "If True, only compute progress loss for the last frame in the sequence"
        },
    )
    progress_loss_type: str = field(
        default="l2",
        metadata={"help": "Type of progress loss: 'l1', 'l2', or 'discrete'"},
    )
    progress_discrete_bins: int = field(
        default=10,
        metadata={
            "help": "Number of discrete bins for progress when using discrete loss (default: 10)"
        },
    )
    progress_loss_weight: float = field(default=1.0)
    subtask_ntp_loss_weight: float = field(default=1.0)
    subtask_done_loss_weight: float = field(
        default=1.0, metadata={"help": "Weight of the explicit done-status token loss."}
    )
    subtask_language_done_field_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Additional per-sample normalized NTP weight for the done value inside joint dense-planner JSON. This balances the short done field against the longer subtask field without gating subtask output."
        },
    )
    subtask_done_pairwise_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the Bradley-Terry completion-vs-matched-negative ranking loss. Zero preserves the original absolute-BCE recipe."
        },
    )
    subtask_etg_decision_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the causal keep/change/complete cross-entropy read from the final progress token. Zero preserves older models."
        },
    )
    subtask_late_keep_loss_multiplier: float = field(
        default=1.0,
        metadata={
            "help": "Within each task, multiply existing RTG and ETG loss weights for non-initial KEEP rows whose current local progress lies in the configured interval. One disables the intervention."
        },
    )
    subtask_late_keep_progress_min: float = field(default=0.7)
    subtask_late_keep_progress_max: float = field(default=0.9)
    subtask_local_progress_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of dense C51 progress supervision at the current-subtask-conditioned done token. Zero disables the auxiliary objective."
        },
    )
    subtask_instruction_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight of successor/current-instruction token loss."},
    )
    subtask_internal_transition_language_fraction: float = field(
        default=0.0,
        metadata={
            "help": "For the V57 Cortex planner, target effective internal CHANGE mass inside the current_subtask/memory_update NTP objective. Zero preserves natural-source weighting; terminal completion and initialization are never reweighted."
        },
    )
    subtask_visual_alignment_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of cosine alignment between a history-blind visual-state token and the detached target-subtask token embedding. Zero preserves the original planner exactly."
        },
    )
    subtask_progress_token_contrastive_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the history-blind adjacent-subtask lexical contrastive loss read from the existing final progress token. Candidate vocabulary rows are detached, so this objective can only improve the causal visual/task representation and cannot move the answer prototypes. Zero preserves the V22 model, prompt, and forward path exactly."
        },
    )
    subtask_task_only_ntp_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of a GigaBrain-style task-and-visual-only auxiliary NTP view that generates the complete target subtask without completed-language history. Zero preserves the original planner exactly."
        },
    )
    subtask_event_loss_weight: float = field(
        default=1.0,
        metadata={
            "help": "Weight for best-frame multiclass MIL on positive transition windows"
        },
    )
