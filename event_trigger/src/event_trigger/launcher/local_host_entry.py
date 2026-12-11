"""Explicit experimental recipient/accounting wrapper; native loop is unchanged."""

import argparse
import json
from pathlib import Path
import os


def resident_episode(argv):
    """Freeze one local job, then enter its host in the existing model process."""
    if len(argv) != 1:
        raise ValueError("A resident local job requires its exact frozen launch plan")
    plan = json.loads(argv[0])
    from .latest import freeze, preflight

    checked = preflight(plan)
    root, source, _ = freeze(plan)
    from .local_channel import atomic

    atomic(root / "preflight.json", checked)
    os.environ["EVENT_TRIGGER_ACTIVE_RUN"] = str(root)
    arguments = [
        "--framework-root",
        str(source),
        "--config",
        str(root / "config.json"),
        "--output",
        str(root),
        "--task",
        plan["task"],
        "--seed",
        str(plan["seed"]),
        "--episode-index",
        str(plan["episode_index"]),
    ]
    controller = plan.get("controller", "local")
    if controller == "codex" and plan.get("auth_file"):
        arguments += [
            "--auth-file",
            str(Path(plan["auth_file"]).expanduser().resolve()),
        ]
    atomic(
        root / "command.json",
        dict(
            command=arguments,
            controller=controller,
            resident_host=True,
            source_pinned_to=plan["framework_root"],
        ),
    )
    if controller == "codex":
        from .codex_host import main as codex_main

        return codex_main(arguments)
    return main(arguments)


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    args, _ = parser.parse_known_args(argv)
    config = json.loads(args.config.read_text())
    from . import local_host

    old_usage, old_channel = local_host.SessionUsage, local_host.LocalChannel
    if config.get("agent", {}).get("decision_mode") == "delegated_v2":
        from .delegated_usage import DelegatedUsage
        from .delegation import DelegatedChannel

        local_host.SessionUsage, local_host.LocalChannel = (
            DelegatedUsage,
            DelegatedChannel,
        )
    try:
        return local_host.main(argv)
    finally:
        local_host.SessionUsage, local_host.LocalChannel = old_usage, old_channel


if __name__ == "__main__":
    main()
