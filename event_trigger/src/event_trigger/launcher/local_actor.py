"""One projected event, then one complete decision and the next event."""

import hashlib
import fcntl
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone

from .local_channel import atomic


def bind_actor(root, sessions_root=None, session_log=None):
    root = Path(root)
    with (root / "actor_binding.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _bind_actor(root, sessions_root, session_log)


def _bind_actor(root, sessions_root=None, session_log=None):
    root = Path(root)
    identity = os.environ.get("CODEX_THREAD_ID")
    if not identity:
        raise ValueError(
            "An existing CODEX_THREAD_ID is required; no model process is launched"
        )
    binding = root / "actor_binding.json"
    if binding.exists():
        if json.loads(binding.read_text())["thread_id"] != identity:
            raise ValueError("Another persistent agent owns this episode")
        return
    if session_log:
        path = Path(session_log).resolve()
    else:
        base = Path(sessions_root or Path.home() / ".codex/sessions").expanduser()
        matches = list(base.glob("*/*/*/*" + identity + ".jsonl"))
        if len(matches) != 1:
            raise ValueError("Cannot identify actual token log; supply --session-log")
        path = matches[0]
    if not path.is_file():
        raise ValueError("Actual session log is missing")
    atomic(
        binding,
        dict(
            thread_id=identity,
            session_path=str(path.resolve()),
            controller="existing persistent agent; local channel",
        ),
    )


def contracts(schema):
    def resolve(item):
        return schema["$defs"][item["$ref"].split("/")[-1]] if "$ref" in item else item

    result = []
    for item in schema["properties"]["decision"]["anyOf"]:
        branch = resolve(item)
        props = branch["properties"]
        row = dict(mode=props["mode"]["enum"][0], required=branch["required"])
        for key in (
            "steps",
            "press_arms",
            "press_actions",
            "release_outcomes",
            "acquired_arms",
            "interaction_outcome",
        ):
            if key in props:
                row[key] = props[key]
        result.append(row)
    return result


def wait_event(root, after=-1):
    root = Path(root)
    while True:
        for name in ("result.json", "failure.json", "operator_cancelled.json"):
            path = root / name
            if path.exists():
                return dict(
                    finished=True,
                    record_path=str(path),
                    result=json.loads(path.read_text()),
                    view_images=[],
                )
        current = root / "current_event.json"
        if current.exists():
            event = json.loads(current.read_text())
            if event["index"] > after:
                if not _assert_delivery_context(root, event):
                    time.sleep(0.05)
                    continue
                packet = json.loads(Path(event["input_path"]).read_text())
                schema = json.loads(Path(event["schema_path"]).read_text())
                return dict(
                    event={
                        k: event[k]
                        for k in (
                            "event_id",
                            "index",
                            "step_id",
                            "input_path",
                            "schema_path",
                        )
                    },
                    input=packet,
                    decision_schema=schema,
                    context_generation=event.get("context_generation", 0),
                    decision_contracts=contracts(schema),
                    view_images=[
                        dict(
                            path=item.get("codex_preview", {}).get(
                                "path", item["path"]
                            ),
                            camera=item.get("camera"),
                            role=item.get("role"),
                            relative_ack=item.get("relative_ack"),
                        )
                        for item in event["images"]
                    ],
                )
        time.sleep(0.2)


def submit(root, event_id, decision_file):
    return submit_decision(root, event_id, json.loads(Path(decision_file).read_text()))


def resume_wait(root, event_id, decision):
    """Verify the consumed submission, then only wait beyond its event index."""
    root = Path(root)
    if not event_id.startswith("local-") or "/" in event_id or "\\" in event_id:
        raise ValueError("Invalid recovery event identity; no decision submitted")
    folder = root / "events" / event_id
    with (root / "actor_submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        event = json.loads((folder / "event.json").read_text())
        if event["event_id"] != event_id:
            raise ValueError("Recovery event identity changed; no decision submitted")
        if (
            type(event["index"]) is not int
            or event["index"] < 0
            or hashlib.sha256(Path(event["input_path"]).read_bytes()).hexdigest()
            != event["input_sha256"]
        ):
            raise ValueError(
                "Recovery evidence identity changed; no decision submitted"
            )
        expected = decision if "decision" in decision else dict(decision=decision)
        canonical = lambda value: json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        identity = hashlib.sha256(canonical(expected).encode()).hexdigest()
        submitted = folder / "decision.json"
        if submitted.exists() and canonical(
            json.loads(submitted.read_text())
        ) != canonical(expected):
            raise ValueError(
                "Recovery decision differs from recorded submission; no decision submitted"
            )
        retired_path = folder / "retired.json"
        if retired_path.exists():
            retired = json.loads(retired_path.read_text())
            if (
                retired.get("event_id") != event_id
                or retired.get("physical_actions") != 0
                or retired.get("disposition") != "not_executed"
            ):
                raise ValueError(
                    "Invalid recovery retirement receipt; no decision submitted"
                )
            disposition = "retired_without_execution"
        else:
            delivered_path = folder / "delivered.json"
            if not submitted.exists() or not delivered_path.exists():
                raise ValueError(
                    "No confirmed submission receipt for recovery; no decision submitted"
                )
            delivered = json.loads(delivered_path.read_text())
            if (
                delivered.get("event_id") != event_id
                or delivered.get("input_sha256") != event["input_sha256"]
            ):
                raise ValueError(
                    "Recovery delivery receipt changed; no decision submitted"
                )
            disposition = "submission_recorded_execution_not_inferred"
        with (root / "transport_recoveries.jsonl").open("a") as journal:
            journal.write(
                json.dumps(
                    dict(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        event_id=event_id,
                        after_index=event["index"],
                        decision_sha256=identity,
                        disposition=disposition,
                        operation="resume_wait",
                        physical_dispatch=False,
                    )
                )
                + "\n"
            )
    # Never call submit_decision here, even if the old CLI died before an ACK.
    # Its exact receipt is evidence of submission, not proof of execution.
    return wait_event(root, after=event["index"])


def submit_decision(root, event_id, decision):
    root = Path(root)
    with (root / "actor_submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _submit_decision(root, event_id, decision)


def _submit_decision(root, event_id, decision):
    event = json.loads((root / "current_event.json").read_text())
    retired = root / "events" / event_id / "retired.json"
    if retired.exists():
        return json.loads(retired.read_text())["index"]
    if event["event_id"] != event_id:
        raise ValueError("Stale event; no decision submitted")
    if (
        hashlib.sha256(Path(event["input_path"]).read_bytes()).hexdigest()
        != event["input_sha256"]
    ):
        raise ValueError("Current evidence changed; no decision submitted")
    path = Path(event["decision_path"])
    if path.exists() or Path(event["delivered_path"]).exists():
        raise ValueError(
            "Decision already submitted; uncertain dispatch must never be replayed"
        )
    if not _assert_delivery_context(root, event):
        return event["index"]
    if "decision" not in decision:
        decision = dict(decision=decision)
    # The actor calls submit only AFTER receiving text and all requested views
    # in the previous successful tool result. Preparing files is not delivery.
    atomic(path, decision)
    atomic(
        event["delivered_path"],
        dict(
            event_id=event_id,
            input_sha256=event["input_sha256"],
            acknowledged_after_successful_prior_text_and_image_delivery=True,
        ),
    )
    return event["index"]


def _assert_delivery_context(root, event):
    # A compaction can happen while the host is waiting on this very event.
    # Refresh here rather than waiting for the next submitted decision to
    # discover it; the 5-second background collector is not a delivery fence.
    if (root / "actor_binding.json").exists():
        from .session_usage import SessionUsage

        collector = SessionUsage(root)
        collector.refresh()
        generation = len(collector.compactions)
        if generation > event.get("context_generation", 0):
            atomic(
                root / "context_refresh_requested.json",
                dict(
                    event_id=event["event_id"],
                    context_generation=generation,
                    physical_dispatch=False,
                ),
            )
            return False
    return True
