"""Park an episode's same coordinator conversation while its worker runs.

Only public routing/final receipts enter this lifecycle. It grants no robot
decision, semantic commit or evidence-delivery permission.
"""

from datetime import datetime, timezone
import fcntl
from functools import wraps
import json
import os
from pathlib import Path
import secrets

from .local_channel import atomic


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def enabled(root):
    path = Path(root) / "config.json"
    return (
        path.exists()
        and read(path)
        .get("agent", {})
        .get("delegation", {})
        .get("coordinator_lifecycle")
        == "event_parked"
    )


def state_path(root):
    return Path(root) / "delegation/coordinator_lifecycle.json"


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def synchronized(function):
    @wraps(function)
    def call(root, *args, **kwargs):
        directory = Path(root) / "delegation"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "coordinator_lifecycle.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return function(root, *args, **kwargs)

    return call


def _owner(root):
    binding = read(Path(root) / "actor_binding.json")
    if binding["thread_id"] != os.environ.get("CODEX_THREAD_ID"):
        raise ValueError(
            "Only the actual persistent episode coordinator owns this lifecycle"
        )
    return binding


def _spawned(binding, agent, root, worker, event):
    from .delegation import worker_spawn_contract

    expected = worker_spawn_contract(root)
    calls = set()
    for line in Path(binding["session_path"]).open():
        if '"reasoning"' in line or '"response_item"' not in line:
            continue
        value = json.loads(line).get("payload", {})
        if value.get("type") == "function_call" and "spawn_agent" in value.get(
            "name", ""
        ):
            arguments = value.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            # Message bodies may be encrypted in public transcripts. Verify
            # observable creation metadata; exact native worker/window ownership
            # and subsequent actual evidence binding are checked independently.
            if (
                arguments.get("fork_turns") == "none"
                and arguments.get("task_name") == worker.replace("-", "_")
                and all(arguments.get(key) == value for key, value in expected.items())
            ):
                calls.add(value["call_id"])
        elif (
            value.get("type") == "function_call_output"
            and value.get("call_id") in calls
        ):
            result = value.get("output", {})
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except ValueError:
                    continue
            if isinstance(result, dict) and result.get("task_name") == agent:
                return True
    return False


@synchronized
def resume(root):
    if not enabled(root):
        raise ValueError("Coordinator parking is not configured")
    root = Path(root)
    binding = _owner(root)
    path = state_path(root)
    state = read(path) if path.exists() else {}
    if state and state["thread_id"] != binding["thread_id"]:
        raise ValueError("Coordinator lifecycle owner changed")
    if state.get("phase") == "closed":
        return dict(closed=True)
    prior = {key: state[key] for key in ("worker_id", "event_id") if key in state}
    atomic(
        path, dict(state, phase="active", thread_id=binding["thread_id"], after=now())
    )
    return prior


@synchronized
def park(root, worker, event, agent):
    if not enabled(root):
        raise ValueError("Coordinator parking is not configured")
    root = Path(root)
    binding = _owner(root)
    assignment = read(root / "delegation/events" / event / "assignment.json")
    if (
        assignment["worker_id"] != worker
        or assignment["coordinator_thread_id"] != binding["thread_id"]
    ):
        raise ValueError("Parking must bind the exact created worker/window")
    if (
        not isinstance(agent, str)
        or "/" not in agent
        or not _spawned(binding, agent, root, worker, event)
    ):
        raise ValueError("No actual public collaboration spawn receipt for the worker")
    active = read(root / "delegation/active_worker.json")
    if active["worker_id"] != worker or (root / "result.json").exists():
        return dict(already_window_done=True, worker_id=worker, event_id=event)
    value = dict(
        phase="parked",
        thread_id=binding["thread_id"],
        worker_id=worker,
        event_id=event,
        worker_agent=agent,
        park_token=secrets.token_hex(16),
        after=now(),
    )
    atomic(state_path(root), value)
    return dict(
        coordinator_parked=True,
        worker_id=worker,
        event_id=event,
        park_token=value["park_token"],
        instruction="Immediately final status=coordinator_parked with this park_token; worker completion wakes this same conversation",
    )


@synchronized
def close(root):
    if not enabled(root):
        return {}
    root = Path(root)
    binding = _owner(root)
    if not any(
        (root / name).exists()
        for name in (
            "result.json",
            "failure.json",
            "delegation_failure.json",
            "cancel_requested.json",
            "delegation/evidence_blocked.json",
            "delegation/budget_admission_stop.json",
        )
    ):
        raise ValueError(
            "An unresolved active episode cannot be closed by routing metadata"
        )
    atomic(
        state_path(root),
        dict(phase="closed", thread_id=binding["thread_id"], after=now()),
    )
    return dict(coordinator_closed=True)


def callback(root, worker, event):
    if not enabled(root):
        return None
    root = Path(root)
    path = state_path(root)
    state = read(path) if path.exists() else {}
    process = root / "delegation/workers" / worker / "pump_process.json"
    first = read(process)["event_id"] if process.exists() else event
    agent = state.get("worker_agent") if state.get("worker_id") == worker else None
    return dict(
        worker_id=worker,
        first_event_id=first,
        target=agent.rsplit("/", 1)[0] if agent else None,
        meaning="Routing notification only; no control judgment or task outcome",
    )


def _public_final(binding, timestamp):
    for line in Path(binding["session_path"]).open():
        if '"reasoning"' in line or '"message"' not in line:
            continue
        row = json.loads(line)
        value = row.get("payload", {})
        if (
            row.get("timestamp") == timestamp
            and row.get("type") == "response_item"
            and value.get("type") == "message"
            and value.get("role") == "assistant"
            and value.get("phase") in ("final", "final_answer")
        ):
            text = "".join(
                x.get("text", "")
                for x in value.get("content", [])
                if x.get("type") in ("text", "output_text")
            )
            if text.startswith("```"):
                text = "\n".join(text.splitlines()[1:-1])
            try:
                return json.loads(text)
            except ValueError:
                return None
    return None


@synchronized
def effective_finished(root, binding, actual):
    """One proved parked final is a suspension, never episode completion."""
    if not enabled(root) or not state_path(root).exists() or not actual:
        return actual
    state = read(state_path(root))
    if state["thread_id"] != binding["thread_id"]:
        raise ValueError("Coordinator receipt belongs to another conversation")
    if _time(actual) < _time(state["after"]):
        return None
    if state["phase"] != "parked":
        return actual
    accepted = state.get("accepted_public_final_at")
    if accepted:
        return None if accepted == actual else actual
    final = _public_final(binding, actual)
    if (
        isinstance(final, dict)
        and final.get("status") == "coordinator_parked"
        and final.get("park_token") == state["park_token"]
    ):
        atomic(state_path(root), dict(state, accepted_public_final_at=actual))
        return None
    return actual
