"""One episode-owned local router; collaboration creation stays with the caller.

The router launches and collects deterministic window pumps as ordinary child
processes. Only bounded metadata crosses the coordinator's model boundary.
"""

import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .local_channel import atomic


def _terminal(root):
    return next(
        (
            root / n
            for n in (
                "result.json",
                "failure.json",
                "operator_cancelled.json",
                "cancel_requested.json",
            )
            if (root / n).exists()
        ),
        None,
    )


def _directory(root):
    path = Path(root) / "delegation/router"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _publish(root, value, previous=None):
    folder = _directory(root) / "messages"
    folder.mkdir(exist_ok=True)
    index = len(list(folder.glob("*.json")))
    result = dict(value, routing_sequence=index)
    if previous:
        result.update(
            completed_worker_id=previous["worker_id"],
            completed_first_event_id=previous["event_id"],
        )
    atomic(folder / f"{index:06d}.json", result)


def run(root):
    from . import delegation as d

    root = Path(root)
    directory = _directory(root)
    owner = d.coordinator(root)
    with (directory / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        try:
            metadata = d.step(root)
            while True:
                _publish(root, metadata, previous)
                if (
                    metadata.get("finished")
                    or metadata.get("error")
                    or metadata.get("budget_blocked")
                ):
                    atomic(directory / "result.json", metadata)
                    return metadata
                if metadata.get("evidence_blocked"):
                    # No new model turns are admitted. Preserve the exact live
                    # scene and ticket for external diagnosis/cancellation.
                    while _terminal(root) is None:
                        time.sleep(0.2)
                    return metadata
                window = dict(
                    worker_id=metadata["worker_id"], event_id=metadata["event_id"]
                )
                while True:
                    d.launch_pump(root, window["worker_id"], window["event_id"])
                    result = d.collect_pump(
                        root, window["worker_id"], window["event_id"]
                    )
                    if not result.get("needs_evidence_recovery"):
                        break
                    _publish(root, result, window)
                    path = (
                        d.worker_directory(root, window["worker_id"])
                        / "pump_result.json"
                    )
                    # recover-evidence archives only a confirmed unsubmitted
                    # window. The router cannot authorize or initiate recovery.
                    while path.exists() and _terminal(root) is None:
                        if (root / "delegation/evidence_blocked.json").exists():
                            return dict(evidence_blocked=True, finished=False)
                        time.sleep(0.1)
                    if _terminal(root) is not None:
                        return dict(finished=True, record_path=str(_terminal(root)))
                previous, metadata = window, result
        except BaseException as error:
            from .delegated_budget import BudgetAdmissionBlocked

            if isinstance(error, BudgetAdmissionBlocked):
                result = dict(
                    budget_blocked=True, finished=False, budget_admission=error.receipt
                )
            else:
                failure = dict(
                    error_type=type(error).__name__,
                    error=str(error),
                    coordinator_thread_id=owner,
                    replay_allowed=False,
                )
                atomic(root / "delegation_failure.json", failure)
                result = dict(error=failure, finished=False)
            _publish(root, result, previous)
            atomic(directory / "result.json", result)
            return result


def launch(root):
    from . import delegation as d

    root = Path(root)
    directory = _directory(root)
    owner = d.coordinator(root)
    with (directory / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "process.json"
        if path.exists():
            record = d.read(path)
            if record["owner"] != owner:
                raise ValueError("Episode router has another execution owner")
            if d.process_alive(record) or (directory / "result.json").exists():
                return record
            raise RuntimeError("Episode router disappeared; never restart or replay")
        intent = directory / "launch_intent.json"
        if intent.exists():
            raise RuntimeError(
                "Episode router launch has no confirmed process receipt; never restart or replay"
            )
        command = [
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
            "delegate",
            "--run",
            str(root),
            "--action",
            "run-router",
        ]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        with (directory / "router.log").open("ab") as log:
            # If the caller is interrupted around Popen, absence of process.json
            # must not authorize a second router. Existing confirmed launches
            # still use their exact PID/start-time receipt above.
            atomic(intent, dict(owner=owner, state="starting"))
            process = subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        fields = (
            (Path("/proc") / str(process.pid) / "stat")
            .read_text()
            .rsplit(")", 1)[1]
            .split()
        )
        record = dict(pid=process.pid, start_ticks=fields[19], owner=owner)
        atomic(path, record)
        return record


def next_metadata(
    root,
    worker=None,
    first_event=None,
    *,
    request_token=None,
    request_kind="router-next",
):
    from . import delegation as d

    root = Path(root)
    if request_token is not None and not re.fullmatch(r"[0-9a-f]{32}", request_token):
        raise ValueError("Invalid routing metadata request token")
    directory = _directory(root)
    record = launch(root)
    owner = d.identity()
    with (directory / "delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cursor_path = directory / "coordinator_cursor.json"
        cursor = (
            d.read(cursor_path)
            if cursor_path.exists()
            else dict(owner=owner, next_sequence=0)
        )
        if cursor["owner"] != owner:
            raise ValueError("Metadata cursor belongs to another coordinator")
        receipt_path = (
            directory / "delivery_receipts" / (request_token + ".json")
            if request_token
            else None
        )
        scope = dict(
            owner=owner,
            worker=worker,
            first_event=first_event,
            request_kind=request_kind,
        )
        if receipt_path is not None and receipt_path.exists():
            receipt = d.read(receipt_path)
            if receipt["scope"] != scope:
                raise ValueError("Routing receipt belongs to another owner or window")
            sequence = receipt["sequence"]
            if cursor["next_sequence"] not in (sequence, sequence + 1):
                raise ValueError(
                    "Routing receipt is stale; never replay another window"
                )
            if cursor["next_sequence"] == sequence:
                atomic(cursor_path, dict(cursor, next_sequence=sequence + 1))
            return receipt["message"]
        path = directory / "messages" / f"{cursor['next_sequence']:06d}.json"
        while not path.exists():
            if not d.process_alive(record):
                raise RuntimeError(
                    "Episode router ended without the next metadata; no replay"
                )
            time.sleep(0.1)
        message = d.read(path)
        if cursor["next_sequence"] == 0:
            if worker or first_event:
                raise ValueError("First router metadata cannot complete another window")
        elif (
            message.get("completed_worker_id"),
            message.get("completed_first_event_id"),
        ) != (worker, first_event):
            raise ValueError(
                "Router metadata does not complete this exact worker/window"
            )
        # Persist the exact response before consuming its sequence. An interrupted
        # caller can finish this same delivery without selecting another window.
        # This receipt never submits a decision, spawns an actor or restarts a router.
        if receipt_path is not None:
            atomic(
                receipt_path,
                dict(scope=scope, sequence=cursor["next_sequence"], message=message),
            )
        cursor["next_sequence"] += 1
        atomic(cursor_path, cursor)
        return message
