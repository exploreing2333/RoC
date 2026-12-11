"""The standalone project's canonical launcher, channel and external outputs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .config import PROJECT_ROOT
from .local_channel import atomic


def load_profile():
    value = json.loads((PROJECT_ROOT / "config/default.json").read_text())
    value.update(json.loads((PROJECT_ROOT / "config/profiles/latest.json").read_text()))
    value["framework_root"] = str(PROJECT_ROOT)
    value["python"] = sys.executable
    value["deployment_config"] = str(
        Path(
            os.environ.get(
                "EVENT_TRIGGER_CONFIG", str(PROJECT_ROOT / value["deployment_config"])
            )
        )
        .expanduser()
        .resolve()
    )
    value["output_root"] = str(
        Path(
            os.environ.get(
                "EVENT_TRIGGER_RUNS", str(Path.home() / "event-trigger-runs")
            )
        )
        .expanduser()
        .resolve()
    )
    value["sessions_root"] = str(
        Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "sessions"
    )
    return value


def build_plan(
    config,
    *,
    name=None,
    output=None,
    task=None,
    seed=None,
    episode_index=None,
    deployment=None,
    controller=None,
    decision_mode="single",
    **unused,
):
    framework = Path(config["framework_root"]).resolve()
    deployment = Path(deployment or config["deployment_config"]).resolve()
    task = task or config["task"]
    seed = config["seed"] if seed is None else seed
    index = config["episode_index"] if episode_index is None else episode_index
    if type(seed) is not int or type(index) is not int or index < 0:
        raise ValueError(
            "Explicit integer seed and nonnegative episode index are required"
        )
    if not isinstance(task, str) or not task.isidentifier():
        raise ValueError("Task must be a native Python identifier")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = (
        Path(output).resolve()
        if output
        else Path(config["output_root"]) / (name or f"{task}_s{seed}_e{index}_{stamp}")
    )
    root = root.resolve()
    selected = controller or config["controller"]
    if selected not in ("local", "codex"):
        raise ValueError("Unknown controller")
    if decision_mode not in ("single", "delegated_v2") or (
        decision_mode != "single" and selected != "local"
    ):
        raise ValueError("delegated_v2 is an explicit local-channel experiment")
    if root.is_relative_to(PROJECT_ROOT) or root.is_relative_to(framework):
        raise ValueError("Runtime outputs must be outside both source trees")
    agent = (
        json.loads(deployment.read_text()).get("agent", {})
        if deployment.is_file()
        else {}
    )
    return dict(
        schema="event_trigger.launcher.latest-plan.v1",
        framework_root=str(framework),
        deployment_config=str(deployment),
        output=str(root),
        task=task,
        seed=seed,
        episode_index=index,
        controller=selected,
        python=config["python"],
        model=agent.get("model", "gpt-6.1-sol"),
        effort=agent.get("effort", "xhigh"),
        decision_mode=decision_mode,
        decision_topology="single persistent actor"
        if decision_mode == "single"
        else "background pump and stage workers",
        source_selection="current standalone source frozen at launch",
        runtime_entry="event_trigger.launcher.cli:main",
        actor_presentation="actor_view_v2",
        waiting_owner="host"
        if selected == "codex"
        else "code-mode tool; yielded cells require actor continuation",
        invariants=dict(
            review_horizon=32,
            approved_prefix_limit=32,
            correction_limit=5,
            initialization_model_calls=0,
            standard_decision_loop=True,
        ),
    )


def freeze(plan):
    root = Path(plan["output"])
    root.mkdir(parents=True, exist_ok=False)
    source = Path(plan["framework_root"]).resolve()
    snapshot = root / "framework_source"
    snapshot.mkdir()
    from event_trigger.snapshot_assets import copier, shared_store

    copy_file = copier(source, shared_store())
    for name in (
        "src",
        "skills",
        "docs",
        "licenses",
        "config",
        "bin",
        "tools",
        "tests",
        "vendor",
    ):
        if (source / name).is_dir():
            shutil.copytree(
                source / name,
                snapshot / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                copy_function=copy_file,
            )
    prompt_manifest = source / "assets/prompt_integrity.json"
    if prompt_manifest.is_file():
        (snapshot / "assets").mkdir(exist_ok=True)
        shutil.copy2(prompt_manifest, snapshot / "assets/prompt_integrity.json")
    for path in source.iterdir():
        if path.is_file() and (
            path.name
            in (
                "README.md",
                "AGENTS.md",
                "pyproject.toml",
                ".gitignore",
                "config.example.json",
                "evaluation.example.json",
            )
            or path.name.startswith(("NOTICE", "LICENSE"))
        ):
            shutil.copy2(path, snapshot / path.name)
    if not (snapshot / "src/event_trigger").is_dir():
        import event_trigger

        shutil.copytree(
            Path(event_trigger.__file__).resolve().parent,
            snapshot / "src/event_trigger",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in snapshot.rglob("*")
        if path.is_file()
    }
    atomic(
        root / "source_snapshot.json",
        dict(
            source_root=str(source),
            files=hashes,
            layout="single bundled controller and launcher source",
        ),
    )
    shutil.copy2(plan["deployment_config"], root / "config.json")
    # Freeze the selected decision topology with the deployment settings.
    settings = json.loads((root / "config.json").read_text())
    settings.setdefault("agent", {})["decision_mode"] = plan.get(
        "decision_mode", "single"
    )
    atomic(root / "config.json", settings)
    atomic(
        root / "launch_manifest.json",
        dict(
            plan,
            native_output=str(root / "episode/rollout"),
            framework_source=str(snapshot),
            launcher_source=str(snapshot),
            local_channel_version=1,
        ),
    )
    return root, snapshot, snapshot


def preflight(plan):
    from event_trigger.validation import validate

    report = validate(config=plan["deployment_config"], synthetic=False)
    if not report["ok"]:
        raise RuntimeError("Launch preflight failed: " + json.dumps(report["failures"]))
    return report


def run(plan, *, no_live_video=False, auth_file=None, codex=None):
    checked = preflight(plan)
    root, source, launcher = freeze(plan)
    atomic(root / "preflight.json", checked)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(launcher / "src"), str(source / "src"))),
    )
    env["EVENT_TRIGGER_ACTIVE_RUN"] = str(root)
    if plan["controller"] == "local":
        entry = (
            "local_host_entry"
            if plan.get("decision_mode") == "delegated_v2"
            else "local_host"
        )
        command = [
            plan["python"],
            "-u",
            "-m",
            "event_trigger.launcher." + entry,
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
        if no_live_video:
            command.append("--no-live-video")
    else:
        command = [
            plan["python"],
            "-u",
            "-m",
            "event_trigger.launcher.codex_host",
            "--framework-root",
            str(source),
            "--config",
            str(root / "config.json"),
            "--task",
            plan["task"],
            "--seed",
            str(plan["seed"]),
            "--episode-index",
            str(plan["episode_index"]),
            "--output",
            str(root),
        ]
        if no_live_video:
            command.append("--no-live-video")
        if auth_file:
            command += ["--auth-file", str(auth_file)]
        # Let codex_host prefer the deployment's pinned runtime over PATH.
        # Forward only an explicit CLI override here.
        if codex:
            command += ["--codex", str(codex)]
    atomic(root / "command.json", dict(command=command, controller=plan["controller"]))
    return subprocess.call(command, env=env)


def main(argv=None):
    raw = list(argv if argv is not None else sys.argv[1:])
    if raw and raw[0] == "delegate":
        from .delegation import main as delegate_main

        return delegate_main(raw[1:])
    parser = argparse.ArgumentParser(
        description="event_trigger: event-driven control and actor channel"
    )
    parser.add_argument("--profile", choices=("latest",), default="latest")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "infer"):
        command = sub.add_parser(name)
        command.add_argument("--name")
        command.add_argument("--output", type=Path)
        command.add_argument("--config", type=Path)
        command.add_argument("--task")
        command.add_argument("--seed", type=int)
        command.add_argument("--episode-index", type=int)
        command.add_argument("--controller", choices=("local", "codex"))
        command.add_argument(
            "--decision-mode", choices=("single", "delegated_v2"), default="single"
        )
        if name in ("run", "infer"):
            command.add_argument("--no-live-video", action="store_true")
            command.add_argument("--auth-file", type=Path)
            command.add_argument("--codex", type=Path)
    doctor = sub.add_parser("doctor")
    doctor.add_argument("--config", type=Path)
    validate = sub.add_parser(
        "validate", help="Offline source, baseline and execution-contract checks"
    )
    validate.add_argument("--config", type=Path)
    validate.add_argument("--report", type=Path)
    inspect = sub.add_parser(
        "inspect", help="Installed control schema, without model inference"
    )
    inspect.add_argument("--schema", action="store_true")
    task = sub.add_parser(
        "actor-task", help="Fixed first-review actor bootstrap template"
    )
    task.add_argument("--run", type=Path, required=True)
    recovery = sub.add_parser(
        "provider-recovery",
        help="Read-only same-worker plan after an actual provider failure",
    )
    recovery.add_argument("--run", type=Path, required=True)
    campaign = sub.add_parser(
        "campaign", help="Frozen local-actor cohort with bounded concurrency"
    )
    campaign.add_argument(
        "action",
        choices=(
            "init",
            "next",
            "status",
            "revise",
            "parallel",
            "hold",
            "unhold",
            "models-stop",
        ),
    )
    campaign.add_argument("--output", type=Path, required=True)
    campaign.add_argument("--count", type=int, default=30)
    campaign.add_argument("--seed", type=int, default=100000)
    campaign.add_argument("--episode-index", type=int, default=0)
    campaign.add_argument("--task")
    campaign.add_argument("--reason")
    campaign.add_argument("--workers", type=int)
    campaign.add_argument("--cohort", type=Path)
    campaign.add_argument(
        "--controller",
        choices=("local", "codex"),
        help="Pin the episode transport; codex waits in the host between real events",
    )
    campaign.add_argument(
        "--decision-mode",
        choices=("single", "delegated_v2"),
        default="single",
        help="Pin actor topology for the entire cohort; default remains single",
    )
    actor = sub.add_parser(
        "actor", help="Receive one event, or submit then receive the next event"
    )
    actor.add_argument("--run", type=Path, required=True)
    actor.add_argument("--after", type=int, default=-1)
    actor.add_argument("--event")
    actor.add_argument("--submit-file", type=Path)
    actor.add_argument(
        "--decision-json",
        help="A completed public decision, shell-quoted as one argument",
    )
    actor.add_argument(
        "--resume-event",
        help="Verify an existing submission and only wait beyond this event",
    )
    actor.add_argument(
        "--resume-decision-json",
        help="Original decision for receipt verification; never submitted",
    )
    actor.add_argument("--session-log", type=Path)
    actor.add_argument(
        "--compact", action="store_true", help=argparse.SUPPRESS
    )  # Compatibility alias; v2 is unconditional.
    helper = sub.add_parser(
        "actor-helper", help="Fixed code-mode submit/wait/evidence adapter"
    )
    helper.add_argument("--run", type=Path, required=True)
    helper.add_argument(
        "--current-helper",
        action="store_true",
        help="Explicitly record a presentation-only helper upgrade; keep frozen host/actor transport",
    )
    tokens = sub.add_parser("tokens")
    tokens.add_argument("--run", type=Path, required=True)
    tokens.add_argument("--watch", action="store_true")
    tokens.add_argument("--interval", type=float, default=5)
    cost = sub.add_parser(
        "cost", help="Compare finalized actual single-attempt tokens with a reference"
    )
    cost.add_argument("--run", type=Path, required=True)
    cost.add_argument("--reference", type=Path, required=True)
    cost.add_argument("--target-ratio", type=float, default=1 / 3)
    cancel = sub.add_parser(
        "cancel", help="Request cancellation at the next acknowledged decision boundary"
    )
    cancel.add_argument("--run", type=Path, required=True)
    video = sub.add_parser("video")
    video_source = video.add_mutually_exclusive_group(required=True)
    video_source.add_argument("--run", type=Path)
    video_source.add_argument(
        "--episode",
        type=Path,
        help="Offline export from existing native episode records",
    )
    video.add_argument("--style", choices=("source", "presentation"), default="source")
    video.add_argument("--output", type=Path)
    video.add_argument("--watch", action="store_true")
    video.add_argument("--interval", type=float, default=15)
    video.add_argument("--through-step", type=int)
    args = parser.parse_args(argv)
    config = load_profile()
    if args.command == "cost":
        from event_trigger.evaluation.control_cost import compare

        print(
            json.dumps(
                compare(args.run, args.reference, target_ratio=args.target_ratio),
                indent=2,
            )
        )
        return
    if args.command == "campaign":
        if args.controller is not None:
            config = dict(config, controller=args.controller)
        from . import local_campaign

        if args.action == "init":
            from .startup import initialize_campaign

            report = initialize_campaign(
                config,
                args.output,
                count=args.count,
                seed=args.seed,
                episode_index=args.episode_index,
                task=args.task,
                cohort=args.cohort,
                workers=args.workers,
                decision_mode=args.decision_mode,
            )
        elif args.action == "next":
            report = local_campaign.launch_next(args.output)
        elif args.action == "revise":
            if args.controller is None:
                existing = json.loads((args.output / "campaign.json").read_text())
                config = dict(config, controller=existing["controller"])
            report = local_campaign.revise(config, args.output, reason=args.reason)

        elif args.action == "parallel":
            report = local_campaign.set_parallelism(
                args.output, args.workers, reason=args.reason
            )
        elif args.action in ("hold", "unhold"):
            report = local_campaign.set_launch_barrier(
                args.output, args.action == "hold", reason=args.reason
            )
        elif args.action == "models-stop":
            report = local_campaign.stop_models(
                args.output,
                reason=args.reason
                or "Explicit request to release idle resident models",
            )
        else:
            report = local_campaign.status(args.output)
        print(json.dumps(report, indent=2))
        return
    if args.command in ("plan", "run", "infer"):
        plan = build_plan(
            config,
            name=args.name,
            output=args.output,
            task=args.task,
            seed=args.seed,
            episode_index=args.episode_index,
            deployment=args.config,
            controller=args.controller,
            decision_mode=args.decision_mode,
        )
        if args.command == "plan":
            print(json.dumps(plan, indent=2))
            return
        raise SystemExit(
            run(
                plan,
                no_live_video=args.no_live_video,
                auth_file=args.auth_file,
                codex=args.codex,
            )
        )
    if args.command in ("doctor", "validate"):
        from event_trigger.validation import validate as check

        report = check(config=args.config, synthetic=args.command == "validate")
        if getattr(args, "report", None):
            target = args.report.resolve()
            if target.is_relative_to(PROJECT_ROOT):
                parser.error("Validation reports belong outside the source tree")
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic(target, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(0 if report["ok"] else 1)
    if args.command == "inspect":
        from event_trigger.cli import main as inspect_main

        return inspect_main(["inspect", *(["--schema"] if args.schema else [])])
    if args.command == "actor-task":
        from event_trigger.api import actor_task

        print(json.dumps(actor_task(args.run), ensure_ascii=False))
        return
    if args.command == "provider-recovery":
        from .provider_recovery import plan

        print(json.dumps(plan(args.run), ensure_ascii=False))
        return
    if args.command in ("actor", "actor-helper"):
        manifest_path = args.run / "launch_manifest.json"
        manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        )
        frozen = manifest.get("launcher_source")
        current_helper = args.command == "actor-helper" and args.current_helper
        if frozen and not current_helper:
            from .source_tree import ensure_source

            ensure_source(frozen, argv or sys.argv[1:])
        if args.command == "actor-helper":
            deployed_path = args.run / "config.json"
            deployed = (
                json.loads(deployed_path.read_text()) if deployed_path.exists() else {}
            )
            if deployed.get("agent", {}).get("decision_mode") == "delegated_v2":
                if current_helper:
                    parser.error(
                        "Experimental transport is frozen for the whole attempt; no live upgrades"
                    )
                from .delegate_helper import coordinator_source

                print(json.dumps(dict(source=coordinator_source(args.run.resolve()))))
                return
            from .actor_helper_v2 import source

            script = source(args.run.resolve())
            if current_helper:
                if not manifest_path.is_file():
                    parser.error(
                        "A recorded existing run is required for a helper upgrade"
                    )
                module = Path(__file__).with_name("actor_helper_v2.py")
                script_hash = hashlib.sha256(script.encode()).hexdigest()
                revisions = args.run / "helper_revisions"
                revisions.mkdir(exist_ok=True)
                recorded = revisions / (script_hash + ".js")
                recorded.write_text(script)
                with (args.run / "helper_revisions.jsonl").open("a") as log:
                    log.write(
                        json.dumps(
                            dict(
                                timestamp=datetime.now(timezone.utc).isoformat(),
                                source_path=str(module),
                                source_sha256=hashlib.sha256(
                                    module.read_bytes()
                                ).hexdigest(),
                                generated_source_path=str(recorded),
                                generated_source_sha256=script_hash,
                                scope="Presentation only; frozen host/actor transport and current decision binding unchanged",
                            )
                        )
                        + "\n"
                    )
            print(json.dumps(dict(source=script)))
            return
        from .local_actor import (
            bind_actor,
            submit,
            submit_decision,
            wait_event,
            resume_wait,
        )

        bind_actor(args.run, config.get("sessions_root"), args.session_log)

        def emit(packet):
            from .presentation import present

            packet = present(args.run, packet)
            print(json.dumps(packet, separators=(",", ":")))

        if args.resume_event or args.resume_decision_json:
            if (
                not args.resume_event
                or not args.resume_decision_json
                or args.event
                or args.submit_file
                or args.decision_json
                or args.after != -1
            ):
                parser.error(
                    "Recovery requires only --resume-event and --resume-decision-json"
                )
            emit(
                resume_wait(
                    args.run, args.resume_event, json.loads(args.resume_decision_json)
                )
            )
            return
        if args.submit_file and args.decision_json:
            parser.error("Use only one decision source")
        if bool(args.event) != bool(args.submit_file or args.decision_json):
            parser.error("--event and a decision source must be supplied together")
        after = (
            submit_decision(args.run, args.event, json.loads(args.decision_json))
            if args.decision_json
            else submit(args.run, args.event, args.submit_file)
            if args.submit_file
            else args.after
        )
        emit(wait_event(args.run, after))
        return
    if args.command == "tokens":
        manifest = json.loads((args.run / "launch_manifest.json").read_text())
        if manifest.get("controller") == "codex":
            if args.watch:
                parser.error(
                    "Use Framework token reporting for Codex controller watches"
                )
            sys.path.insert(0, str(Path(manifest["framework_source"]) / "src"))
            from event_trigger.reporting import tokens as report_tokens

            print(json.dumps(report_tokens(args.run / "run"), indent=2))
            return
        from .session_usage import SessionUsage

        if args.interval <= 0:
            parser.error("--interval must be positive")
        deployed = json.loads((args.run / "config.json").read_text())
        if deployed.get("agent", {}).get("decision_mode") == "delegated_v2":
            from .delegated_usage import DelegatedUsage

            collector = DelegatedUsage(args.run)
        else:
            collector = SessionUsage(args.run)
        previous = None
        while True:
            collector.refresh()
            report = json.loads((args.run / "controller_token_usage.json").read_text())
            if not args.watch or report.get("reported_through") != previous:
                print(json.dumps(report), flush=True)
                previous = report.get("reported_through")
            if not args.watch:
                break
            time.sleep(min(args.interval, 30))
        return
    if args.command == "cancel":
        atomic(
            args.run / "cancel_requested.json",
            dict(
                reason="Explicit operator cancellation",
                requested_at=datetime.now(timezone.utc).isoformat(),
            ),
        )
        print(
            json.dumps(
                dict(
                    requested=True, boundary="after the current acknowledged operation"
                )
            )
        )
        return
    if args.command == "video":
        if args.run:
            manifest = json.loads((args.run / "launch_manifest.json").read_text())
            source = Path(manifest["framework_source"])
            target = (
                args.run / "run" if manifest.get("controller") == "codex" else args.run
            )
        else:
            source, target = PROJECT_ROOT, args.episode
        env = dict(os.environ, PYTHONPATH=str(source / "src"))
        command = [
            config["python"],
            "-m",
            "event_trigger.cli",
            "video",
            "--episode",
            str(target),
            "--style",
            args.style,
            "--interval",
            str(args.interval),
        ]
        if args.output:
            command += ["--output", str(args.output)]
        if args.watch:
            command.append("--watch")
        if args.through_step is not None:
            command += ["--through-step", str(args.through_step)]
        raise SystemExit(subprocess.call(command, env=env))
