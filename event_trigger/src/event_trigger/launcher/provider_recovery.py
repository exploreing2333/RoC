"""Read-only restart plan for an actual failed provider turn, never robot motion."""

import json
from pathlib import Path
import shlex
import sys

from .delegation import process_alive
from .worker_bootstrap import script


TRANSIENT = frozenset(
    ("server_overloaded", "rate_limit_exceeded", "network_error", "response_timeout")
)


def plan(root):
    root = Path(root).resolve()

    def load(path):
        return json.loads(path.read_text())

    def no(reason):
        return dict(
            recoverable=False, reason=reason, read_only=True, physical_dispatch=False
        )

    if any(
        (root / name).exists()
        for name in (
            "result.json",
            "failure.json",
            "operator_cancelled.json",
            "cancel_requested.json",
            "delegation_failure.json",
            "delegation/evidence_blocked.json",
            "delegation/budget_admission_stop.json",
        )
    ):
        return no(
            "Terminal, cancelled or explicitly held episode; do not restart or replay"
        )
    process = root / "delegation/router/process.json"
    if not process.is_file() or not process_alive(load(process)):
        return no("Episode router is not live; never restart or replay")
    event = load(root / "current_event.json")
    active = load(root / "delegation/active_worker.json")
    folder = root / "delegation/events" / event["event_id"]
    prepared_path = folder / "prepared.json"
    if not prepared_path.is_file():
        return no("Current view is not prepared; use the existing context recovery")
    prepared = load(prepared_path)
    worker = active["worker_id"]
    if prepared.get("recovery_pending"):
        return no("An existing read-only recovery token is pending")
    if (
        prepared.get("thread_id") != active.get("thread_id")
        or prepared["worker_id"] != worker
    ):
        return no("Current worker binding differs")
    if (
        any(
            (folder / name).exists()
            for name in (
                "staged.json",
                "decision_attempt.json",
                "relay_intent.json",
                "control_contract_failure.json",
            )
        )
        or Path(event["decision_path"]).exists()
        or Path(event["delivered_path"]).exists()
    ):
        return no("Current submission may exist; do not replay or replace it")
    binding = load(
        root / "delegation/agents" / prepared["thread_id"] / "actor_binding.json"
    )
    error = None
    for line in Path(binding["session_path"]).open():
        if "task_started" not in line and "task_complete" not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        value = row.get("payload", {})
        if row.get("type") != "event_msg":
            continue
        if value.get("type") == "task_started":
            error = None
        elif value.get("type") == "task_complete":
            fault = value.get("error") or {}
            error = (
                dict(timestamp=row["timestamp"], turn_id=value.get("turn_id"), **fault)
                if fault.get("codex_error_info") in TRANSIENT
                else None
            )
    if not error:
        return no("No outstanding confirmed transient provider error")
    lifecycle = load(root / "delegation/coordinator_lifecycle.json")
    agent = (
        lifecycle.get("worker_agent") if lifecycle.get("worker_id") == worker else None
    )
    if not agent:
        return no("No actual parked-worker agent identity is recorded")
    source = Path(load(root / "launch_manifest.json")["framework_source"]) / "src"
    command = shlex.join(
        [
            "env",
            "PYTHONPATH=" + str(source),
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
            "delegate",
            "--run",
            str(root),
            "--action",
            "worker-helper",
            "--worker",
            worker,
            "--event",
            event["event_id"],
        ]
    )
    bootstrap = script(command).replace(
        'store("worker_helper",source);',
        'store("worker_helper",source);\nstore("bounded_worker_view",null);',
        1,
    )
    return dict(
        recoverable=True,
        read_only=True,
        physical_dispatch=False,
        new_scene=False,
        agent=agent,
        thread_id=prepared["thread_id"],
        worker_id=worker,
        event_id=event["event_id"],
        step_id=event["step_id"],
        provider_error=error,
        instruction="Follow up this same worker, retaining its conversation and subtask. First run this read-only bootstrap to restore tool-local bindings and current evidence. Do not resubmit any old decision or change the configured model. Then finish the current independent judgment.",
        bootstrap=bootstrap,
    )
