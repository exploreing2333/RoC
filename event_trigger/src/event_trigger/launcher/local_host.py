"""Run the current Framework decision loop with the packaged local channel."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import traceback
from types import SimpleNamespace

from .local_channel import LocalChannel, atomic
from .session_usage import SessionUsage


def install_cancellation_guard(session, root):
    """Stop between real commands, including inside long event-free segments."""
    setup = session.setup
    cancelled = Path(root) / "cancel_requested.json"

    def before_dispatch(operation):
        def checked(*args, **kwargs):
            if cancelled.exists():
                raise KeyboardInterrupt(
                    "Operator cancellation before the next native command"
                )
            return operation(*args, **kwargs)

        return checked

    def guarded_setup(*args, **kwargs):
        if cancelled.exists():
            raise KeyboardInterrupt("Operator cancellation before native setup")
        packet = setup(*args, **kwargs)
        receipt = getattr(session.model, "standalone_provider_receipt", None)
        if receipt is not None:
            from event_trigger import bindings

            lifecycle = (
                dict(bindings._resident_models.receipt)
                if bindings._resident_models is not None
                else {}
            )
            atomic(
                Path(root) / "loaded_model_receipt.json",
                dict(
                    receipt,
                    model_lifecycle=lifecycle,
                    episode_index=session.episode_index,
                ),
            )
        session.task.take_action = before_dispatch(session.task.take_action)
        # Guarded EEF and initial-joint return execute synchronized motion
        # directly, without task.take_action. Keep both dispatch paths guarded.
        controller = session.native.controller
        controller.execute = before_dispatch(controller.execute)
        return packet

    session.setup = guarded_setup


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--no-live-video", action="store_true")
    args = parser.parse_args(argv)
    root, source = args.output.resolve(), args.framework_root.resolve()
    sys.path.insert(0, str(source / "src"))
    from event_trigger import bindings
    from event_trigger.runtime import inspect_composition
    from event_trigger.policy_agent.robodojo.skill.decision_loop import (
        run_decision_cycle,
        TokenBudgetExceeded,
    )
    from event_trigger.policy_agent.robodojo.skill.evidence_delivery import EvidenceDelivery
    from event_trigger.policy_agent.robodojo.skill.working_memory import NOTES_HEADER

    config = json.loads(args.config.read_text())
    token_limit = config.get("agent", {}).get("max_total_tokens", 0)
    if type(token_limit) is not int or token_limit < 0:
        raise ValueError("agent.max_total_tokens must be a nonnegative integer")
    from event_trigger.policy_agent.robodojo.skill import run as policy_runtime

    policy_runtime.MODEL = config.get("agent", {}).get("model", "gpt-6.1-sol")
    policy_runtime.EFFORT = config.get("agent", {}).get("effort", "xhigh")
    bindings.configure(config)
    bindings.prepare_environment()
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [
            str(source / "src"),
            *bindings.python_paths(),
            os.environ.get("PYTHONPATH", ""),
        ]
    )
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    os.environ["CODEX_MAX_TOTAL_TOKENS"] = str(token_limit)
    from event_trigger.engine import episode_tools as adapter

    if not getattr(adapter, "_composition_installed", False):
        adapter = inspect_composition()
    options = config["system0"]["options"]
    adapter.DEFAULT_RUN_DIR = Path(options["run_dir"])
    adapter.DEFAULT_CHECKPOINT = Path(options["checkpoint_path"])
    adapter.DEFAULT_PROGRESS_CONFIG = Path(options["progress_run_config"])
    native, agent = root / "episode/rollout", root / "episode/agent"
    shutil.copytree(source / "skills/hybrid-policy", agent)
    (agent / "scratch").mkdir()
    (agent / "NOTES.md").write_text(NOTES_HEADER)
    atomic(
        agent / "workspace.json",
        dict(
            python_executable=sys.executable,
            notes_path=str(agent / "NOTES.md"),
            history_path=str(native / "original_policy_history.json"),
            episode_experience_path=str(native / "experience/manifest.json"),
            decision_schema_path=str(agent / "context/decision_schema.json"),
            evidence_reader_path=str(agent / "context/read_evidence.py"),
            robot_reference_path=str(agent / "context/robot_tool_reference.json"),
        ),
    )
    private = root / "private/controller"
    private.mkdir(parents=True)
    usage = SessionUsage(root)
    policy = SimpleNamespace(
        workspace=private,
        agent_workspace=agent,
        thread_id="existing-agent-episode-channel",
        operation_specs=adapter.tool_specs("gpt_only"),
        image_max_edge=0,
        timeout=86400,
        _evidence_delivery=EvidenceDelivery(),
        _last_attached_images=None,
        _reported_total_tokens=0,
    )
    rollout = adapter.EpisodeTools(
        native, args.seed, args.episode_index, agent / "NOTES.md", task_name=args.task
    )
    install_cancellation_guard(rollout.session, root)
    policy.transport = LocalChannel(root, rollout, usage.refresh)
    manifest_path = root / "launch_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(
        schema="hybrid.launch_manifest.v1",
        task=args.task,
        seed=args.seed,
        episode_index=args.episode_index,
        native_output=str(native),
        framework_source=str(source),
        decision_loop="event_trigger.policy_agent.robodojo.skill.decision_loop.run_decision_cycle",
        transport="packaged local channel; no additional model client",
        local_channel_version=1,
        delivery=[
            "model_view",
            "EvidenceDelivery",
            "InstructionDelivery",
            "InteractionImages",
        ],
        history_retirement="API payload rewriting is not a rewrite of this direct Codex conversation",
    )
    atomic(manifest_path, manifest)
    atomic(root / "status.json", dict(phase="initializing", pid=os.getpid()))
    stop = threading.Event()

    def collect():
        while not stop.wait(5):
            usage.refresh()

    collector = threading.Thread(target=collect, daemon=True)
    collector.start()
    preview = None
    preview_log = None
    if not args.no_live_video:
        preview_log = (root / "preview.log").open("a")
        preview = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "event_trigger.cli",
                "video",
                "--episode",
                str(root),
                "--watch",
            ],
            stdout=preview_log,
            stderr=preview_log,
        )

    def interrupted(sig, frame):
        raise KeyboardInterrupt("Operator signal; uncertain dispatch is never replayed")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        run_decision_cycle(policy, rollout)
        atomic(root / "result.json", rollout.result)
        atomic(
            root / "status.json",
            dict(phase="finished", step_id=rollout.tick, pid=os.getpid()),
        )
    except BaseException as error:
        cancelled = isinstance(error, KeyboardInterrupt)
        budget = isinstance(error, TokenBudgetExceeded)
        kind = (
            "operator_cancelled"
            if cancelled
            else "episode_token_budget"
            if budget
            else "infrastructure_or_protocol_failure"
        )
        atomic(
            root / ("operator_cancelled.json" if cancelled else "failure.json"),
            dict(
                classification=kind,
                error_type=type(error).__name__,
                error=str(error),
                step_id=rollout.tick,
            ),
        )
        traceback.print_exc()
        if rollout.session.started and not rollout.session.finished:
            reason = (
                "operator_cancelled"
                if cancelled
                else "gpt_token_budget_exhausted"
                if budget
                else "host_exception_incomplete"
            )
            atomic(
                root / "result.json", rollout.session._finish(reason, early_stop=True)
            )
        atomic(
            root / "status.json",
            dict(phase=kind, step_id=rollout.tick, pid=os.getpid()),
        )
        raise
    finally:
        try:
            rollout.session.close()
        finally:
            stop.set()
            collector.join(6)
            if collector.is_alive():
                raise RuntimeError(
                    "Episode usage collector did not finish; retire this model host"
                )
            usage.refresh()
            if preview is not None:
                try:
                    preview.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    preview.terminate()
                    preview.wait(timeout=30)
            if preview_log is not None:
                preview_log.close()


if __name__ == "__main__":
    main()
