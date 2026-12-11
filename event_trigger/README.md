# Event Trigger

Event Trigger 1.4.115 is RoC's event-driven control framework. It owns review scheduling, actor prompts, action admission, execution receipts and transactional subtask handoff. Policy, monitor and environment implementations connect through explicit stateful interfaces.

## Install

From this directory, using Python 3.10 or newer:

```bash
python -m pip install '.[test]'
event-trigger inspect --schema
python -m pytest tests -q
```

The Python namespace is `event_trigger`, the distribution and console command are `event-trigger`, and the installed runtime resources are under `share/event-trigger` in the Python environment. `python -m event_trigger.launcher.cli` exposes the same command. The source entry `bin/event-trigger` also supports an explicit `EVENT_TRIGGER_PYTHON` executable.

## Configure and run

Copy `config/providers.example.json` outside the source tree and supply local paths for policy assets, monitor assets and an environment factory. `config/providers.generic.example.json` documents the interface for custom providers. No model weights or environment adapters are bundled.

```bash
export EVENT_TRIGGER_CONFIG=/external/deployment/providers.json
export EVENT_TRIGGER_RUNS=/external/runs
event-trigger doctor --config "$EVENT_TRIGGER_CONFIG"
event-trigger plan --task episode --seed 100000 --episode-index 0
```

`doctor` and `plan` perform no model inference or robot execution. `event-trigger run` freezes the controller and starts the configured environment. The local actor transport waits for authorized decisions; the optional app-server transport needs an external executable and credentials.

The controller preserves ownership of provider state and action queues. Reviews approve an exact bounded prefix, and subtask changes commit only after the current proposal is checked. Interaction handling uses current-subtask semantics and explicit operation declarations. Episode names never select control behavior.

## Reference

- [Architecture](docs/ARCHITECTURE.md)
- [Component interfaces](docs/INTERFACES.md)
- [External assets](docs/ASSETS.md)
- [Actor transport](docs/CODEX_INTERFACE.md)
- [Runtime review instructions](docs/SKILLS.md)

Offline tests cover execution admission, stale decisions, queue ownership, semantic transactions, recording and frozen startup. They do not establish real-model performance or physical task success.

## Development and packaging

After changing source or runtime resources, run `python tools/seal_package.py` to regenerate the integrity manifests, then run the tests. `python tools/check_independence.py` verifies the sealed package and checks for private paths, external source-tree imports and bundled weights. Build an independent wheel with `python -m build` after installing the `build` package.

See [NOTICE.md](NOTICE.md) for attribution. Event Trigger does not redistribute external model parameters or grant rights to those assets.
