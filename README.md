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

## Online Execution

1. Prepare the policy checkpoint, monitor checkpoint, foundation-model assets, and normalization statistics according to [External Assets](event_trigger/docs/ASSETS.md).
2. Copy `event_trigger/config/providers.example.json` to the deployment directory. Set the model paths, policy and monitor CUDA devices, and environment factory. For other providers, use `providers.generic.example.json` and the [component interfaces](event_trigger/docs/INTERFACES.md).
3. Configure the [actor transport](event_trigger/docs/CODEX_INTERFACE.md) and select directories for deployment configuration and episode outputs.
4. Validate the configuration and construct a launch plan:

```bash
export EVENT_TRIGGER_CONFIG=/external/deployment/providers.json
export EVENT_TRIGGER_RUNS=/external/runs

event-trigger doctor --config "$EVENT_TRIGGER_CONFIG"
event-trigger plan --task episode --seed 100000 --episode-index 0
```

`doctor` and `plan` perform configuration and launch checks. After the external assets, environment, and actor transport have been configured, start execution with the same episode arguments:

```bash
event-trigger run --task episode --seed 100000 --episode-index 0
```

The supplied policy interface uses three RGB cameras and 14-dimensional dual-arm joint actions. The environment adapter provides observations and executes actions in that representation. Runtime review and subtask-transition procedures are described in [Architecture](event_trigger/docs/ARCHITECTURE.md) and [Runtime Instructions](event_trigger/docs/SKILLS.md).

## Verification

Run the repository verification command after installation:

```bash
python tools/verify.py
```

This command checks source distribution contents, installed package resources, model imports, and the offline test suite. The tests use synthetic observations and small randomly initialized models. Training with external data and pretrained checkpoints, simulator rollouts, and physical robot execution are separate procedures.

## Packaging

Create the source archive outside the repository:

```bash
python tools/build_release.py --output /external/releases
```

Build individual Python distributions with:

```bash
python -m pip install build
python -m build event_trigger
python -m build monitor
python -m build policy
```

After modifying Event Trigger source or runtime resources, regenerate its integrity manifests with `python event_trigger/tools/seal_package.py` and rerun verification. The source archive and Python distributions exclude model weights, datasets, training outputs, and website media.

## Project Website

The website is maintained on the `gh-pages` branch. The root HTML, CSS, JavaScript, and `assets/` files can also be served locally:

```bash
python3 -m http.server 8000
```

`python3 build_site.py` exports the site to `dist/`. See [Website Maintenance](docs/SITE.md) for the file layout and media attribution.

## License

Original integration code is distributed under the [MIT License](LICENSE). Third-party attribution, applicable license terms, and the pending upstream Monitor license-file confirmation are recorded in [NOTICE.md](NOTICE.md).
