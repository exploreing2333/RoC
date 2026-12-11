# Monitor

## Environment

The monitor is implemented in Python 3.10 or later. The reference software versions are PyTorch 2.8, torchvision 0.23, and Transformers 4.57.6. After installing the appropriate PyTorch build, install the package from the repository root:

```bash
python -m pip install './monitor[test]'
```

Training requires a local Qwen3-VL base model, its processor and tokenizer, and a prepared JSONL dataset. Model parameters and training data are supplied separately.

## Training Procedure

### Data Preparation

Each JSONL row follows the `ProgressSample` schema in `src/monitor/data/dataset_types.py`. The `trajectory.frame_paths` field specifies RGB image paths relative to the JSONL file. Images within a row must have identical dimensions. The `trajectory.target_progress` field contains either continuous values in [0, 1] or normalized distributions over ten progress bins. Continuous values are projected onto adjacent bins by the dataset reader.

Each sample includes causal frame indices, validity masks, annotated subtask indices, the current subtask, completed-subtask history, and successor and completion labels. The eight-frame layout is constructed with `monitor.temporal.taskstart1_transition4_subtask3_layout`. It contains the episode-initial frame, up to four completed-subtask start frames, and three observations from the active subtask; the corresponding masks indicate available observations.

Temporal supervision roles are specified by `sample_role`, including `cortex_initial`, `cortex_stable`, `cortex_transition`, and `cortex_terminal`. The accepted identifiers are defined in `SubtaskRBMBatchCollator.SAMPLE_ROLE_IDS`. Subtask text and temporal boundaries are provided by the dataset annotations.

### Model and Optimization Configuration

Copy `configs/train.yaml` to the experiment directory and set `model.base_model_id` to the local Qwen3-VL directory. The supplied configuration uses ten-bin C51 progress supervision, a binary event objective, and assistant-token supervision for subtask generation. The loss weights are defined in the `loss` section. Language supervision is applied to initialization and semantic-transition samples.

The `training` section specifies batch size, gradient accumulation, learning rate, precision, checkpoint frequency, and data-loader workers. The supplied settings enable bfloat16 and gradient checkpointing; precision settings must match the training hardware. Optional group balancing uses `trajectory.metadata.cortex_task_id` and `data.num_groups` when `data.balanced_groups` is enabled.

### Training Invocation

Run the following command from the repository root after preparing the dataset and configuration:

```bash
monitor-train \
  --config /external/monitor/train.yaml \
  --dataset /external/data/monitor/samples.jsonl \
  --output /external/monitor/trained
```

To initialize from an existing monitor checkpoint, append `--checkpoint /external/monitor/checkpoint`. Without this argument, the progress head is initialized for training over the specified local backbone. The checkpoint argument initializes model parameters; the current CLI does not expose restoration of the optimizer and scheduler state.

For distributed training, use the same arguments with `torchrun`:

```bash
torchrun --nproc_per_node=2 -m monitor.train \
  --config /external/monitor/train.yaml \
  --dataset /external/data/monitor/samples.jsonl \
  --output /external/monitor/trained
```

### Saved Artifacts

At the end of training, the output directory contains model tensors, processor and tokenizer files, and `monitor.yaml`. The latter records the model and data configuration used by the training entry point. Intermediate checkpoints are written according to the `training` settings.

## Inference Procedure

Construct the monitor from the saved checkpoint and its configuration:

```python
from monitor.conditioner import FrozenMonitorConditioner

monitor = FrozenMonitorConditioner(
    checkpoint_path="/external/monitor/trained",
    run_config_path="/external/monitor/trained/monitor.yaml",
    max_new_tokens=96,
    monitor_etg_decode_gate=True,
)
monitor.enable_monitor_transactional_mode()
```

`forward` consumes contiguous RGB history at the configured cadence. `monitor_pending_transition()` returns the pending subtask proposal, and `commit_monitor_transition(...)` commits the validated successor. External semantic updates are applied through `repair_monitor_state(...)` and `sync_gpt_memory(...)`.

The subprocess interface is provided by `monitor.client`. Its worker requires the `flash` extra, installed with `python -m pip install './monitor[flash]'`. `MONITOR_PYTHON` selects a separate worker interpreter when required. Direct construction uses SDPA by default.

## Component Checks

```bash
python -m pytest monitor/tests -q
```

These tests use synthetic samples and small randomly initialized models. Full training requires the external model assets and annotated dataset described above. Source attribution and the upstream license-file status are recorded in [NOTICE.md](NOTICE.md).
