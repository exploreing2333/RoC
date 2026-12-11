# Policy

## Environment

The policy is implemented in Python 3.10 or later. The reference software versions are PyTorch 2.8, torchvision 0.23, and Transformers 4.57.6. After installing the appropriate PyTorch build, install the packages from the repository root:

```bash
python -m pip install './policy[test]' ./monitor
```

Training requires the local Wan backbone, VAE and tokenizer assets, an action-expert initialization checkpoint, and prepared training samples. Asset names and directory structure are specified in [External Assets](../event_trigger/docs/ASSETS.md).

## Training Procedure

### Data Preparation

The dataset is specified by a JSON manifest listing tensor files relative to the manifest location:

```json
{"format": "roc.policy.samples.v1", "samples": ["sample_000001.pt"]}
```

Each file contains an unbatched tensor dictionary and is loaded with `weights_only=True`. A sample spans 33 source observations and 32 actions. Nine video frames are selected at source offsets 0, 4, ..., 32.

| Field | Shape and definition |
| --- | --- |
| `video` | `[3, 9, H, W]`; normalized RGB camera mosaic, with H and W divisible by 16 |
| `action` | `[32, 14]`; normalized absolute joint targets |
| `proprio` | `[T, 14]`; normalized joint state |
| `context`, `context_mask` | `[L, 4096]` T5 embeddings and an `[L]` boolean mask |
| `frame_index`, `memory_subtask_start` | Integer scalar tensors specifying the source step and active-subtask boundary |
| `event_anchor_latents` | `[C, 2, h, w]`; independently encoded episode-initial and recent frames |
| `event_anchor_frame_indices` | `[2]`; `[0, t-8]`, or `[0, -1]` when the recent frame is unavailable |
| `event_anchor_valid_mask` | `[2]` booleans indicating valid memory frames |
| `event_anchor_group_id` | Integer scalar identifying samples with the same episode and subtask context |
| `action_is_pad`, `image_is_pad` | Optional boolean padding masks of length 32 and 9 |

Images are arranged using the camera mosaic and processor specified in the training configuration. Joint states and actions are normalized using training-set statistics. The episode-initial and recent images are encoded independently by the external VAE, and the annotated subtask is encoded by the external T5 encoder.

For a source step `t`, the recent frame is taken from `t-8` only when it belongs to the active subtask. Otherwise, its index is set to -1 and its validity mask is false. `policy.data.memory_indices` computes these indices. Memory group identifiers must remain consistent with the episode and annotated subtask boundaries.

### Model and Optimization Configuration

Copy `configs/train.yaml` to the experiment directory. Set `data.train.manifest` to the sample manifest, `model.action_dit_pretrained_path` to the action-expert initialization checkpoint, and `output_dir` to the training output directory. Set `POLICY_MODEL_ROOT` to the local foundation-model asset root.

The supplied configuration uses three RGB cameras, 14-dimensional joint actions, and a 32-action prediction horizon. Batch size, data-loader workers, learning rate, precision, optimization limits, and checkpoint intervals are configured in the same YAML file. The video and action objectives are combined during training. Media evaluation is disabled in the prepared-sample configuration.

### Training Invocation

```bash
export POLICY_MODEL_ROOT=/external/models
policy-train --config /external/policy/train.yaml
```

For distributed training, launch the same entry point with Accelerate:

```bash
accelerate launch --multi_gpu --num_processes 2 -m policy.train \
  --config /external/policy/train.yaml
```

DeepSpeed configurations additionally require `python -m pip install './policy[train-distributed]'` and the corresponding Accelerate configuration.

### Checkpoints and Resumption

The trainer records the resolved configuration as `config.yaml` in the output directory. Checkpoint frequency and retention are controlled by `save_every`, `save_at_steps`, and `max_checkpoints_to_keep`.

To resume training, set `resume` in the YAML configuration and invoke the training command again. A full training-state directory restores the saved training state. A model checkpoint file loads model parameters without restoring the optimizer state. The normalization statistics used to prepare the samples must be retained as `dataset_stats.json` beside the deployed run's `config.yaml`.

## Deployment Procedure

`policy.provider.create_system0(arguments)` loads the policy checkpoint and creates the monitor client. The Event Trigger configuration supplies the policy checkpoint, model asset root, monitor checkpoint, monitor configuration, and environment factory. See [External Assets](../event_trigger/docs/ASSETS.md) for the required files.

The included online provider assigns the policy and monitor to separate CUDA devices. `MONITOR_PYTHON` selects the monitor worker interpreter when a separate environment is used. The environment adapter supplies the camera observations and joint-action interface expected by the trained policy.

## Component Checks

```bash
python -m pytest policy/tests -q
```

The component tests evaluate memory indexing, gradient propagation, attention masks, and agreement between training and cached inference using small randomly initialized models. Full training requires the external model assets and prepared dataset described above. Source attribution is provided in [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
