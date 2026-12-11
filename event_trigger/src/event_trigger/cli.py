import argparse
import json
import os
from pathlib import Path
import sys
import subprocess

from . import bindings
from .paths import SKILL_ROOT


def read_config(path):
    config = json.loads(Path(path).read_text())
    bindings.configure(config)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Persistent GPT hybrid policy with external system0/system0.5/environment interfaces"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    evaluation = sub.add_parser(
        "evaluate",
        help="Run a fixed cohort with frozen code, isolated episodes, live video and token summaries",
    )
    evaluation.add_argument("--plan", type=Path, required=True)
    evaluation.add_argument("--batch", type=Path, required=True)
    inspect = sub.add_parser(
        "inspect",
        help="Print active class chain and tool schema without loading backends",
    )
    inspect.add_argument("--schema", action="store_true")
    doctor = sub.add_parser(
        "doctor",
        help="Check packaged resources and optionally import configured factories",
    )
    doctor.add_argument("--config", type=Path)
    video = sub.add_parser("video", help="Render public three-camera actual-ACK video")
    video.add_argument("--episode", type=Path, required=True)
    video.add_argument("--watch", action="store_true")
    video.add_argument("--interval", type=float, default=15)
    video.add_argument("--through-step", type=int)
    video.add_argument("--output", type=Path)
    video.add_argument("--style", choices=("source", "presentation"), default="source")
    tokens = sub.add_parser(
        "tokens", help="Report the latest cumulative GPT token usage"
    )
    token_source = tokens.add_mutually_exclusive_group(required=True)
    token_source.add_argument("--episode", type=Path)
    token_source.add_argument("--batch", type=Path)
    tokens.add_argument("--watch", action="store_true")
    tokens.add_argument("--interval", type=float, default=15)
    run = sub.add_parser(
        "run", help="Run one fresh isolated episode; backends are explicitly configured"
    )
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--task", required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--episode-index", type=int, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--jail", type=Path, required=True)
    run.add_argument("--no-live-video", action="store_true")
    run.add_argument("--codex", type=Path, default=Path("/usr/local/bin/codex"))
    run.add_argument(
        "--auth-file",
        type=Path,
        default=Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
        / "auth.json",
    )
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        from .evaluation.campaign import main as evaluate

        return evaluate(["--plan", str(args.plan), "--batch", str(args.batch)])
    if args.command in ("video", "tokens"):
        from . import reporting

        if args.command == "tokens":
            if args.episode and args.watch:
                parser.error("--watch requires --batch for token reporting")
            report = (
                reporting.publish_batch_tokens(
                    args.batch, watch=args.watch, interval=args.interval
                )
                if args.batch
                else reporting.tokens(args.episode)
            )
            print(json.dumps(report, indent=2))
        else:
            reporting.video(
                args.episode,
                watch=args.watch,
                interval=args.interval,
                through_step=args.through_step,
                output=args.output,
                style=args.style,
            )
        return
    if args.command == "doctor":
        from .integrity import check

        report = check()
        if args.config:
            config = read_config(args.config)
            report["factories_importable"] = {
                name: callable(bindings.factory(config[name]["factory"]))
                for name in ("system0", "system05", "environment")
            }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command == "inspect":
        from .runtime import inspect_composition

        adapter = inspect_composition()
        report = dict(
            tools_mro=[c.__name__ for c in adapter.EpisodeTools.__mro__],
            session_mro=[c.__name__ for c in adapter.HybridDirectSession.__mro__],
        )
        if args.schema:
            report["tools"] = adapter.tool_specs(hybrid_direct=True)
        print(json.dumps(report, indent=2))
        return
    config = read_config(args.config)
    from .engine import episode_tools as adapter

    options = config["system0"].get("options", {})
    adapter.DEFAULT_RUN_DIR = Path(options.get("run_dir", "system0"))
    adapter.DEFAULT_CHECKPOINT = Path(options.get("checkpoint_path", "system0"))
    adapter.DEFAULT_PROGRESS_CONFIG = Path(
        options.get("progress_run_config", "system05")
    )
    agent = config.get("agent", {})
    decision_transport = agent.get("decision_transport", "completed_turn")
    if decision_transport not in ("completed_turn", "continuous_tool"):
        raise ValueError(
            "agent.decision_transport must be completed_turn or continuous_tool"
        )
    os.environ["HYBRID_DECISION_TRANSPORT"] = decision_transport
    sys.argv = [
        sys.argv[0],
        "--role-file",
        str(SKILL_ROOT / "SKILL.md"),
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--episode-index",
        str(args.episode_index),
        "--output",
        str(args.output.resolve()),
        "--jail",
        str(args.jail.resolve()),
        "--model",
        agent.get("model", "gpt-6.1-sol"),
        "--effort",
        agent.get("effort", "xhigh"),
        "--codex",
        str(args.codex.resolve()),
        "--auth-file",
        str(args.auth_file.resolve()),
    ]
    from .runtime import run_episode

    if not args.no_live_video:
        subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "event_trigger.cli",
                "video",
                "--episode",
                str(args.output.resolve()),
                "--watch",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    run_episode()


if __name__ == "__main__":
    sys.exit(main())
