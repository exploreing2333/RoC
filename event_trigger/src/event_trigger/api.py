"""Public planning, validation and existing-actor interfaces for integrations."""

import json
from pathlib import Path
import shlex
import sys

from .paths import PROJECT_ROOT


def plan(
    *,
    config=None,
    output,
    task,
    seed,
    episode_index,
    controller="local",
    decision_mode="single",
):
    from .launcher.latest import build_plan, load_profile

    return build_plan(
        load_profile(),
        deployment=config,
        output=output,
        task=task,
        seed=seed,
        episode_index=episode_index,
        controller=controller,
        decision_mode=decision_mode,
    )


def infer(
    *,
    config,
    output,
    task,
    seed,
    episode_index,
    controller="local",
    codex=None,
    auth_file=None,
    live_video=True,
    decision_mode="single",
):
    """Freeze then run a fresh episode; caller supplies real external providers."""
    from .launcher.latest import run

    value = plan(
        config=config,
        output=output,
        task=task,
        seed=seed,
        episode_index=episode_index,
        controller=controller,
        decision_mode=decision_mode,
    )
    return run(value, no_live_video=not live_video, codex=codex, auth_file=auth_file)


def validate(*, config=None, synthetic=True):
    from .validation import validate as check

    return check(config=config, synthetic=synthetic)


def actor_task(run):
    """One fixed template, with episode and packaged command substituted only."""
    run = Path(run).resolve()
    if not (run / "current_event.json").exists():
        raise ValueError("Start an actor only after the first real review is ready")
    manifest = json.loads((run / "launch_manifest.json").read_text())
    source = Path(manifest["framework_source"])
    command = shlex.join(
        [
            "env",
            "PYTHONPATH=" + str(source / "src"),
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
        ]
    )
    mode = manifest.get("decision_mode", "single")
    template = (
        source
        / (
            "config/COORDINATOR_V2_PROMPT.txt"
            if mode == "delegated_v2"
            else "config/ACTOR_PROMPT.txt"
        )
    ).read_text()
    agent = json.loads((run / "config.json").read_text()).get("agent", {})
    if (
        mode == "delegated_v2"
        and agent.get("delegation", {}).get("coordinator_lifecycle") == "event_parked"
    ):
        template = (source / "config/COORDINATOR_PARKED_PROMPT.txt").read_text()
    return dict(
        run=str(run),
        first_review_ready=True,
        one_persistent_actor=True,
        decision_mode=mode,
        task=template.replace("{RUN}", str(run)).replace("{HYBRIDCTL}", command),
        configured_agent=json.loads((run / "config.json").read_text()).get("agent", {}),
        reproduce_current_local_actor=dict(
            model=agent.get("model", "gpt-6.1-sol"),
            effort=agent.get("effort", "xhigh"),
        ),
        permissions="Inherit the caller-authorized agent permissions; recorded separately from model settings",
    )
