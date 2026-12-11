"""Canonical host-driven Codex entry with the existing native decision loop."""

import argparse
import json
import os
from pathlib import Path
import shutil
import threading

from .local_channel import atomic


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--codex", type=Path)
    parser.add_argument("--auth-file", type=Path)
    parser.add_argument("--no-live-video", action="store_true")
    args = parser.parse_args(argv)
    root = args.output.resolve()
    config = json.loads(args.config.read_text())
    binary = (
        args.codex
        or config.get("agent", {}).get("codex_binary")
        or shutil.which("codex")
    )
    if not binary:
        raise ValueError("An installed Codex executable is required")
    os.environ["EVENT_TRIGGER_ACTIVE_RUN"] = str(root)
    native_run = root / "run"
    atomic(
        root / "status.json",
        dict(
            phase="initializing",
            pid=os.getpid(),
            controller="codex",
            waiting_owner="host",
            host_emitted_wait_requests=0,
        ),
    )
    manifest = json.loads((root / "launch_manifest.json").read_text())
    manifest.update(
        controller="codex",
        actor_presentation="actor_view_v2",
        native_output=str(root / "runtime/episode/rollout"),
        decision_loop="event_trigger.policy_agent.robodojo.skill.decision_loop.run_decision_cycle",
        waiting_owner="host; model is idle between actual review events",
    )
    manifest["decision_transport"] = config.get("agent", {}).get(
        "decision_transport", "completed_turn"
    )
    if manifest["decision_transport"] == "continuous_tool":
        manifest["waiting_owner"] = (
            "host; one completed bound decision tool remains pending during execution; code-mode waits on the same cell"
        )
    atomic(root / "launch_manifest.json", manifest)
    stop = threading.Event()
    offset = 0

    def mirror():
        nonlocal offset
        events = native_run / "private/codex/decision_events.jsonl"
        if events.exists():
            with events.open() as stream:
                stream.seek(offset)
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        offset = position
                        break
                    event = json.loads(line)
                    metadata = {
                        key: event[key]
                        for key in (
                            "timestamp",
                            "turn_id",
                            "category",
                            "will_retry",
                            "attempt",
                            "delay_seconds",
                            "retry_at_utc",
                            "burst_attempt_limit",
                        )
                        if key in event
                    }
                    atomic(
                        root / "status.json",
                        dict(
                            phase=event["event"],
                            pid=os.getpid(),
                            step_id=event.get("step_id"),
                            controller="codex",
                            waiting_owner="host",
                            host_emitted_wait_requests=0,
                            **metadata,
                        ),
                    )
        for name in ("result.json", "failure.json", "TOKEN_BUDGET_STOP.json"):
            if (native_run / name).exists():
                atomic(root / name, json.loads((native_run / name).read_text()))
        preview = native_run / "preview"
        if preview.exists() and not (root / "preview").exists():
            (root / "preview").symlink_to(preview, target_is_directory=True)

    def collect():
        while not stop.wait(5):
            mirror()

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    command = [
        "run",
        "--config",
        str(args.config),
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--episode-index",
        str(args.episode_index),
        "--output",
        str(native_run),
        "--jail",
        str(root / "runtime"),
        "--codex",
        str(binary),
    ]
    if args.auth_file:
        command += ["--auth-file", str(args.auth_file)]
    if args.no_live_video:
        command.append("--no-live-video")
    try:
        from event_trigger.cli import main as run

        return run(command)
    except BaseException as error:
        atomic(
            root / "failure.json",
            dict(
                classification="infrastructure_or_protocol_failure",
                error_type=type(error).__name__,
                error=str(error),
            ),
        )
        raise
    finally:
        stop.set()
        thread.join(10)
        mirror()
        if thread.is_alive():
            raise RuntimeError("Codex metadata collector did not finish")


if __name__ == "__main__":
    main()
