# RoC: Reasoning on Call

[Project Website](https://exploreing2333.github.io/RoC/) · [Paper and Supplement](assets/papers/roc-paper-and-supplement.pdf) · [arXiv](https://arxiv.org/abs/2611.26341)

This repository contains the event-driven controller, visual progress monitor, and video/action policy for RoC. The controller schedules review, executes approved action prefixes, and commits subtask transitions. The monitor estimates progress and proposes subtask updates, while the policy produces action sequences from visual observations and subtask conditioning.

## Repository Organization

| Directory | Contents | Entry point |
| --- | --- | --- |
| [`event_trigger/`](event_trigger/README.md) | Controller, actor transport, runtime configuration, and interface documentation | `event-trigger` |
| [`monitor/`](monitor/README.md) | Progress model, dataset reader, and training implementation | `monitor-train` |
| [`policy/`](policy/README.md) | Video/action model, prepared-sample reader, and training implementation | `policy-train` |
| `tests/` | Tests of interactions between the three packages | `python -m pytest tests -q` |
| `tools/` | Source auditing, verification, and archive construction | `python tools/verify.py` |
| `assets/` | Paper, figures, and demonstration media for the project website | — |

The three components are installed as separate Python packages. Model checkpoints, tokenizer assets, normalization statistics, prepared datasets, and robot or simulator adapters are supplied externally.

## Software Environment

Use Python 3.10 or later with PyTorch 2.8, torchvision 0.23, and Transformers 4.57.6. Install the PyTorch build appropriate for the training or deployment hardware, then install the repository packages:

```bash
git clone https://github.com/exploreing2333/RoC.git
cd RoC
python -m pip install './event_trigger[test]' './monitor[test]' './policy[test]'
event-trigger inspect --schema
```

The online provider assigns the policy and monitor to separate CUDA devices. The monitor subprocess requires FlashAttention 2:

```bash
python -m pip install './monitor[flash]'
```

If the monitor worker uses a separate Python environment, install the monitor package there and set `MONITOR_PYTHON` to that environment's Python executable. Direct monitor construction uses SDPA by default.

## Training Procedure

### Monitor

Prepare a JSONL dataset following the `ProgressSample` schema. Each row contains RGB frame paths, causal frame indices, validity masks, progress targets, subtask annotations, and completion labels. Copy `monitor/configs/train.yaml` to the experiment directory and set `model.base_model_id` to the local Qwen3-VL model directory.

```bash
monitor-train \
  --config /external/monitor/train.yaml \
  --dataset /external/data/monitor/samples.jsonl \
  --output /external/monitor/trained
```

The output directory contains model parameters, processor and tokenizer files, and `monitor.yaml`. The optional `--checkpoint` argument initializes parameters from an existing monitor checkpoint. Dataset fields, optimization settings, and distributed invocation are specified in the [Monitor training procedure](monitor/README.md#training-procedure).

### Policy

Prepare tensor samples and a manifest with format identifier `roc.policy.samples.v1`. Each sample contains video observations, joint actions and states, text embeddings, and the episode-initial and recent-frame memory tensors. Copy `policy/configs/train.yaml` to the experiment directory. Set `data.train.manifest`, `model.action_dit_pretrained_path`, and `output_dir`, then supply the foundation-model asset root:

```bash
export POLICY_MODEL_ROOT=/external/models
policy-train --config /external/policy/train.yaml
```

The trainer writes `config.yaml` and checkpoints to the configured output locations. Retain the training normalization statistics as `dataset_stats.json` for deployment. Sample shapes, preprocessing, distributed invocation, and checkpoint resumption are specified in the [Policy training procedure](policy/README.md#training-procedure).

## License

Original integration code is distributed under the [MIT License](LICENSE). Third-party attribution, applicable license terms, and the pending upstream Monitor license-file confirmation are recorded in [NOTICE.md](NOTICE.md).
