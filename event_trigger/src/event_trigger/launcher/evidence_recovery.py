"""Classify public evidence requests without inspecting private model reasoning."""

from datetime import datetime, timezone
import json
from pathlib import Path

from .local_channel import atomic


def helper_binding_loss(root, event, prepared):
    """Prove a public call failed before invoking the stored helper."""
    root = Path(root)
    folder = root / "delegation/events" / event["event_id"]
    if not prepared.get("thread_id") or not all(
        event.get(k) for k in ("decision_path", "delivered_path")
    ):
        return None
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
        or (root / "events" / event["event_id"] / "retired.json").exists()
    ):
        return None
    binding = root / "delegation/agents" / prepared["thread_id"] / "actor_binding.json"
    if not binding.is_file():
        return None
    actor = json.loads(binding.read_text())
    if not actor.get("session_path") or not Path(actor["session_path"]).is_file():
        return None
    after = max(
        datetime.fromisoformat(prepared[k].replace("Z", "+00:00"))
        for k in ("lifecycle_after", "prepared_at")
        if prepared.get(k)
    )
    calls = set()
    proof = None
    for line in Path(actor["session_path"]).open():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        value = row.get("payload", {})
        if row.get("type") != "response_item" or not row.get("timestamp"):
            continue
        if datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")) < after:
            continue
        if value.get("type") == "custom_tool_call":
            code = value.get("input", "")
            if any(
                s in code
                for s in ('eval(load("worker_helper"))', "eval(load('worker_helper'))")
            ):
                calls.add(value.get("call_id"))
        elif (
            value.get("type") == "custom_tool_call_output"
            and value.get("call_id") in calls
        ):
            output = value.get("output", "")
            text = (
                output
                if isinstance(output, str)
                else " ".join(x.get("text", "") for x in output if isinstance(x, dict))
            )
            if "TypeError: eval(...) is not a function" in text:
                proof = dict(
                    call_id=value["call_id"],
                    timestamp=row["timestamp"],
                    error="Stored worker_helper was unavailable before invocation",
                    physical_dispatch=False,
                )
    return proof


def classify(root, event, prepared):
    root = Path(root)
    folder = root / "delegation/events" / event["event_id"]
    capacity = folder / "delivery_capacity_failure.json"
    if capacity.exists():
        record = json.loads(capacity.read_text())
        if (
            record.get("event_id") != event["event_id"]
            or record.get("view_sha256") != prepared["view_sha256"]
        ):
            raise ValueError("Capacity failure does not bind this exact view")
        return dict(
            kind="blocked",
            reason="Host delivery capacity exceeded: "
            f"{record['text_chars']} chars / {record['text_bytes']} bytes; "
            "this is a transport fault, not visual uncertainty.",
            capacity=record,
        )
    loss = helper_binding_loss(root, event, prepared)
    if loss:
        return dict(
            kind="helper_restore",
            proof=loss,
            reason="Reload the official read-only helper for this same unsubmitted worker/view; never replay a decision",
        )
    marker = folder / "delivery_incomplete.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        if (
            record.get("event_id") != event["event_id"]
            or record.get("view_sha256") != prepared["view_sha256"]
        ):
            raise ValueError(
                "Incomplete transport marker does not bind this exact view"
            )
        active_path = root / "delegation/active_worker.json"
        active = json.loads(active_path.read_text()) if active_path.exists() else {}
        if (
            record.get("kind") != "context_retired"
            and active.get("worker_id") == prepared.get("worker_id")
            and active.get("reviews") == 0
        ):
            # A second fresh recipient losing its first full packet is a
            # transport regression, not another isolated recoverable review.
            for prior_path in sorted(
                (root / "delegation/events").glob("*/recovery.json")
            ):
                prior = json.loads(prior_path.read_text())
                old_marker = prior_path.parent / "delivery_incomplete.json"
                if (
                    prior.get("worker_id") == prepared["worker_id"]
                    or not old_marker.exists()
                ):
                    continue
                old = json.loads(old_marker.read_text())
                if old.get("kind") == "context_retired":
                    continue
                return dict(
                    kind="blocked",
                    reason="Repeated initial public-delivery failure across workers; "
                    "stop model calls and repair bootstrap before another attempt.",
                    prior_worker_id=prior.get("worker_id"),
                    current_worker_id=prepared["worker_id"],
                )
        return dict(
            kind="transport_refresh",
            reason="Actual public delivery verification was incomplete",
        )
    binding = root / "delegation/agents" / prepared["thread_id"] / "actor_binding.json"
    actor = json.loads(binding.read_text())
    source = actor.get("session_path")
    after = datetime.fromisoformat(
        prepared.get("lifecycle_after", prepared["prepared_at"]).replace("Z", "+00:00")
    )
    request = None
    review_ended = False
    reported_fatal = None
    if source:
        for line in Path(source).open():
            # Parse public assistant finals only; private reasoning and arbitrary
            # tool bodies never enter this classifier or its result.
            if '"message"' not in line or '"assistant"' not in line:
                continue
            try:
                row = json.loads(line)
                payload = row.get("payload", {})
                if (
                    row.get("type") != "response_item"
                    or payload.get("type") != "message"
                    or payload.get("role") != "assistant"
                    or payload.get("phase") not in ("final", "final_answer")
                    or datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
                    < after
                ):
                    continue
                request = None  # Only the latest actual public final may classify.
                review_ended = False
                reported_fatal = None
                text = "".join(
                    item.get("text", "")
                    for item in payload.get("content", [])
                    if item.get("type") in ("text", "output_text", "input_text")
                )
                if text.startswith("```"):
                    text = "\n".join(text.splitlines()[1:-1])
                value = json.loads(text)
                if (
                    isinstance(value, dict)
                    and value.get("status") == "fatal_error"
                    and value.get("event_id") == event["event_id"]
                    and isinstance(value.get("error"), str)
                    and value["error"].strip()
                ):
                    reported_fatal = value["error"].strip()
                if (
                    isinstance(value, dict)
                    and value.get("status") == "needs_evidence"
                    and value.get("event_id") == event["event_id"]
                ):
                    review_ended = True
                    request = value.get("query")
            except (ValueError, KeyError, TypeError):
                continue
    if reported_fatal is not None:
        return dict(
            kind="blocked",
            block_kind="worker_reported_fatal",
            reported_error=reported_fatal,
            reason="Worker reported fatal_error before submission: " + reported_fatal,
        )
    if isinstance(request, dict):
        # Use the same closed public request parser for every advertised read-only
        # interface. Record/instruction/navigation lookups are not control tools.
        from .evidence_api import _normalize

        try:
            normalized = _normalize(request, event["step_id"])
        except (ValueError, TypeError, KeyError):
            pass
        else:
            kind = {"fields": "field_lookup", "history": "history_lookup"}.get(
                normalized["kind"], "evidence_lookup"
            )
            return dict(
                kind=kind,
                query=request,
                reason="Use the existing exact read-only interface in the same delivered view",
            )
    if review_ended and request is None:
        return continue_review(root, event, prepared)
    return dict(
        kind="blocked",
        reason="No confirmed transport defect or usable bounded evidence request",
    )


def continue_review(root, event, prepared):
    """A delivered but ambiguous scene is a pending judgment, not missing data.

    No outcome, action, contact receipt or control assessment is supplied here.
    Only a fully proved, unsubmitted view may return to its original worker.
    """
    from .bounded_delivery import verify, DeliveryIncomplete

    try:
        verify(root, event["event_id"], prepared)
    except DeliveryIncomplete:
        return dict(
            kind="blocked",
            reason="Public evidence delivery is incomplete; review continuation is forbidden",
        )
    return dict(
        kind="review_continuation",
        reason="Complete evidence was delivered; finish the original native judgment, retaining visual uncertainty",
    )


def blocked(root, event, worker_id, reason, classification=None):
    root = Path(root)
    receipt = dict(
        evidence_blocked=True,
        finished=False,
        worker_id=worker_id,
        current_event_id=event["event_id"],
        step_id=event["step_id"],
        request_id=event["request_id"],
        input_sha256=event["input_sha256"],
        reason=reason,
        physical_dispatch=False,
        scene_retained=True,
        new_model_calls_allowed=False,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    classification = classification or {}
    if classification.get("block_kind") == "worker_reported_fatal":
        receipt.update(
            controller_blocked=True,
            block_kind="worker_reported_fatal",
            reported_error=classification["reported_error"],
        )
    atomic(root / "delegation/evidence_blocked.json", receipt)
    atomic(
        root / "status.json",
        dict(
            phase="controller_blocked"
            if receipt.get("controller_blocked")
            else "evidence_blocked",
            **receipt,
        ),
    )
    return receipt


def reroute_retired(root, worker_id, first_event_id, owner, cursor):
    """Caller holds both launch and decision locks; no old action is submitted."""
    import secrets
    import shutil
    import time
    from . import delegation as d

    root = Path(root)
    event_id = cursor["event_id"]
    native = root / "events" / event_id
    folder = root / "delegation/events" / event_id
    directory = d.worker_directory(root, worker_id)
    process = d.read(directory / "pump_process.json")
    proof = d.read(native / "retired.json")

    def verify():
        old = d.read(native / "event.json")
        assignment = d.read(folder / "assignment.json")
        prepared = d.read(folder / "prepared.json")
        active = d.read(root / "delegation/active_worker.json")
        result = d.read(directory / "pump_result.json")
        if (
            not result.get("needs_evidence_recovery")
            or process["owner"] != owner
            or process["event_id"] != first_event_id
            or proof.get("physical_actions") != 0
            or proof.get("decision_received") is not False
            or proof.get("disposition") != "not_executed"
            or proof.get("event_id") != event_id
            or proof.get("index") != old["index"]
            or proof.get("context_generation", 0) <= old.get("context_generation", 0)
            or old["event_id"] != event_id
            or d.sha(old["input_path"]) != old["input_sha256"]
            or assignment["worker_id"] != worker_id
            or assignment["coordinator_thread_id"] != owner
            or prepared["worker_id"] != worker_id
            or prepared["thread_id"] != active.get("thread_id")
            or active["worker_id"] != worker_id
            or prepared["input_sha256"] != old["input_sha256"]
            or prepared["view_sha256"] != d.sha(folder / "view.json")
            or any(
                (folder / n).exists()
                for n in (
                    "staged.json",
                    "decision_attempt.json",
                    "relay_intent.json",
                    "control_contract_failure.json",
                )
            )
            or Path(old["decision_path"]).exists()
            or Path(old["delivered_path"]).exists()
            or any(
                (root / n).exists()
                for n in (
                    "result.json",
                    "failure.json",
                    "operator_cancelled.json",
                    "cancel_requested.json",
                    "delegation_failure.json",
                )
            )
        ):
            raise ValueError(
                "Context retirement did not prove an unsubmitted zero-action review"
            )
        if (
            d.read(native / "retired.json") != proof
            or d.read(directory / "pump_process.json") != process
            or d.read(directory / "pump_cursor.json") != cursor
        ):
            raise ValueError("Context retirement changed during the old pump exit")

    verify()
    deadline = time.monotonic() + 10
    while d.process_alive(process):
        if time.monotonic() > deadline:
            raise ValueError("Old pump remains live during context re-routing")
        time.sleep(0.05)
    verify()
    archive = directory / "pump_rounds" / ("retired-" + secrets.token_hex(16))
    archive.mkdir(parents=True)
    for name in ("pump_process.json", "pump_result.json"):
        shutil.move(str(directory / name), str(archive / name))
    cursor.pop("next_metadata", None)
    cursor["phase"] = "awaiting_staged"
    atomic(directory / "pump_cursor.json", cursor)
    return dict(
        review_retired=True,
        worker_id=worker_id,
        event_id=first_event_id,
        physical_dispatch=False,
        do_not_replay=True,
        collect_next=True,
    )
