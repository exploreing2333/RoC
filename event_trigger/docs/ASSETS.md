# External model assets

The repository and release archive contain no weights. A deployment supplies all learned parameters, normalization statistics and tokenizers from its own storage. Model loaders use explicit local paths; they do not download missing files.

## Policy

`system0.options.run_dir` contains:

- `config.yaml`: an edited copy of `policy/configs/train.yaml` with the same architecture and processor settings used during training.
- `dataset_stats.json`: the training normalization statistics, in the schema accepted by `policy.datasets.lerobot.utils.normalizer.load_dataset_stats_from_json`.

`system0.options.checkpoint_path` is an external tensor checkpoint containing `mot`, `proprio_encoder`, `step` and `torch_dtype`. The online loader checks model tensors strictly. Filenames are arbitrary; a `step_N.pt` filename additionally checks the payload step. The selected inference implementation expects bfloat16 parameters.

Set `POLICY_MODEL_ROOT` or `system0.asset_root` to the foundation asset root. With the supplied configuration, local assets are resolved beneath that root:

```text
DiffSynth-Studio/Wan-Series-Converted-Safetensors/
  models_t5_umt5-xxl-enc-bf16.safetensors
  Wan2.2_VAE.safetensors
Wan-AI/Wan2.1-T2V-1.3B/
  google/umt5-xxl/                 # tokenizer files
Wan-AI/Wan2.2-TI2V-5B/
  diffusion_pytorch_model*.safetensors  # needed for training initialization
```

Confirm the exact names against `policy.models.wan22.helpers.loader._resolve_configs`. Setting `redirect_common_files: false` resolves the VAE and text encoder under `model_id` instead. Training additionally uses the external `model.action_dit_pretrained_path`. Inference loads the trained action expert from the policy checkpoint.

The provider encodes the monitor's current subtask on demand with the external T5 encoder. It does not require a training-label vocabulary or a task-specific embedding cache.

## Monitor

`system0.options.monitor_checkpoint` points to a local checkpoint directory containing the safetensors shards, model configuration and processor/tokenizer files. `system0.options.progress_run_config` points to an edited `monitor/configs/train.yaml` or the `monitor.yaml` emitted by training. The monitor uses ten C51 progress bins and a tied binary event readout; unsupported checkpoint architectures fail during loading.

The policy and monitor subprocess use separate CUDA devices in the included provider. Override `MONITOR_PYTHON` with an absolute executable path to isolate their environments. The selected worker requires FlashAttention 2. Direct Python monitor construction can use SDPA for offline inspection and component tests.

Keep runtime outputs, authentication and model assets outside the source tree. Model licensing remains the responsibility of the external asset provider; no model redistribution permission is implied by the code license.
