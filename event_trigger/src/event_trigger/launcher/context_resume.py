"""Resume proved, unsubmitted evidence delivery in its original worker.

Retirement or an exact previous operation receipt permits fresh delivery only;
neither an action replay nor an uncertain dispatch can enter this path.
"""

from datetime import datetime, timezone
from pathlib import Path
import secrets
import re
import shutil
import time

from .local_channel import atomic


def _fresh_delivery(root, event, worker, owner, new):
    """A fresh view may follow a confirmed operation, not just compaction."""
    from . import delegation as d
    from .correction_context import _identity

    root = Path(root)
    folder = root / "delegation/events" / event["event_id"]
    active = d.read(root / "delegation/active_worker.json")
    assignment = d.read(folder / "assignment.json")
    if (
        active["worker_id"] != worker
        or not active.get("thread_id")
        or assignment["worker_id"] != worker
        or assignment["coordinator_thread_id"] != owner
        or any(
            (root / n).exists()
            for n in (
                "result.json",
                "failure.json",
                "operator_cancelled.json",
                "delegation_failure.json",
                "cancel_requested.json",
            )
        )
        or any(
            (folder / n).exists()
            for n in (
                "staged.json",
                "decision_attempt.json",
                "relay_intent.json",
                "relayed.json",
                "control_contract_failure.json",
            )
        )
        or Path(event["decision_path"]).exists()
        or Path(event["delivered_path"]).exists()
    ):
        raise ValueError(
            "Fresh delivery requires the exact unsubmitted current view and owner"
        )
    base = dict(
        event_id=event["event_id"],
        worker_id=worker,
        worker_thread_id=active["thread_id"],
        coordinator_thread_id=owner,
        input_sha256=event["input_sha256"],
        context_generation=event.get("context_generation", 0),
        physical_actions=0,
    )
    accepted = active.get("accepted_event_ids", [])
    if not accepted and active.get("reviews", 0) == 0 and event["step_id"] == 0:
        return dict(
            base,
            proof_kind="initial_unsubmitted_view",
            prior_decision_disposition="no_current_submission",
        )
    if not accepted:
        raise ValueError("No confirmed previous operation for this fresh delivery")
    previous = accepted[-1]
    old = d.read(root / "events" / previous / "event.json")
    slot = root / "delegation/events" / previous
    staged = d.read(slot / "staged.json")
    delivered = d.read(old["delivered_path"])
    relayed = d.read(slot / "relayed.json")
    rows = [
        d.read(p)
        for p in (root / "private/controller").glob("decision_*.json")
        if d.read(p).get("turn_id") == previous
    ]
    if len(rows) != 1:
        raise ValueError("Fresh delivery needs one owning-host operation receipt")
    record = rows[0]
    before, after = old["step_id"], event["step_id"]
    if (
        after < before
        or old["index"] >= event["index"]
        or d.sha(old["input_path"]) != old["input_sha256"]
        or staged["worker_id"] != worker
        or staged["worker_thread_id"] != active["thread_id"]
        or staged["event_id"] != previous
        or staged["input_sha256"] != old["input_sha256"]
        or delivered["worker_id"] != worker
        or delivered["coordinator_thread_id"] != owner
        or delivered["evidence_recipient_thread_id"] != active["thread_id"]
        or relayed.get("worker_id") != worker
        or relayed.get("coordinator_thread_id") != owner
        or relayed.get("evidence_recipient_thread_id") != active["thread_id"]
        or delivered["staged_sha256"] != d.sha(slot / "staged.json")
        or relayed["staged_sha256"] != d.sha(slot / "staged.json")
        or d.read(old["decision_path"]) != {"decision": staged["decision"]}
        or record.get("decision") != staged["decision"]
        or record.get("bound_response", {}).get("request_id") != old["request_id"]
        or record.get("physical_before") != before
        or record.get("physical_after") != after
        or type(record.get("physical_actions")) is not int
        or record["physical_actions"] != after - before
    ):
        raise ValueError(
            "Previous operation lacks exact judgment/recipient/ACK binding"
        )
    if record["status"] == "completed":
        if event["request_id"] == old["request_id"]:
            raise ValueError("A completed operation needs a fresh native request")
        return dict(
            base,
            proof_kind="acknowledged_operation",
            previous_event_id=previous,
            previous_physical_actions=record["physical_actions"],
            ack_interval=[before, after],
            prior_decision_disposition="confirmed_completed_not_replayed",
        )
    if (
        record["status"] == "rejected_before_execution"
        and record["physical_actions"] == 0
        and new.get("validation_correction")
    ):
        previous_packet = d.resolved(root, old)
        if _identity(previous_packet) != _identity(new) or any(
            previous_packet.get(k) != new.get(k)
            for k in ("current_state", "current_eef")
        ):
            raise ValueError("Rejected decision cannot change its physical ticket")
        return dict(
            base,
            proof_kind="confirmed_native_rejection",
            previous_event_id=previous,
            prior_decision_disposition="rejected_before_execution",
        )
    raise ValueError("Unknown or incomplete dispatch cannot become delivery recovery")


def proof(root, event, worker, owner):
    from . import delegation as d
    from .correction_context import _identity
    from .stage_memory import lifetime

    root = Path(root)
    folder = root / "delegation/events" / event["event_id"]
    if lifetime(root) != "subtask" or (folder / "prepared.json").exists():
        raise ValueError("Context resume requires the same unprepared subtask worker")
    if d.current(root, event["event_id"]) != event:
        raise ValueError("Context resume ticket changed")
    new = d.resolved(root, event)
    refresh = new.get("context_refresh") or {}
    old_id = refresh.get("retired_event_id")
    if old_id is None:
        return _fresh_delivery(root, event, worker, owner, new)
    if not isinstance(old_id, str) or not re.fullmatch(r"local-[0-9]{4,}", old_id):
        raise ValueError(
            "No confirmed native context retirement for this unprepared review"
        )
    old = d.read(root / "events" / old_id / "event.json")
    retired = d.read(root / "events" / old_id / "retired.json")
    old_folder = root / "delegation/events" / old_id
    old_assignment = d.read(old_folder / "assignment.json")
    assignment = d.read(folder / "assignment.json")
    active = d.read(root / "delegation/active_worker.json")
    if any(
        (root / name).exists()
        for name in (
            "result.json",
            "failure.json",
            "operator_cancelled.json",
            "delegation_failure.json",
            "cancel_requested.json",
        )
    ):
        raise ValueError("A terminal or cancelled scene cannot resume")
    if (
        refresh.get("physical_actions") != 0
        or refresh.get("prior_decision_disposition") != "not_executed"
        or refresh.get("context_generation") != event.get("context_generation")
        or retired.get("physical_actions") != 0
        or retired.get("decision_received") is not False
        or retired.get("disposition") != "not_executed"
        or retired.get("event_id") != old_id
        or retired.get("index") != old["index"]
        or old["index"] >= event["index"]
        or retired.get("context_generation") != event.get("context_generation")
        or old.get("context_generation", 0) >= event.get("context_generation", 0)
        or (old["request_id"], old["step_id"])
        != (event["request_id"], event["step_id"])
        or d.sha(old["input_path"]) != old["input_sha256"]
        or old_assignment["worker_id"] != worker
        or assignment["worker_id"] != worker
        or old_assignment["coordinator_thread_id"] != owner
        or assignment["coordinator_thread_id"] != owner
        or active["worker_id"] != worker
        or not active.get("thread_id")
    ):
        raise ValueError(
            "Context retirement lacks exact zero-action worker/owner/ticket binding"
        )
    previous = d.resolved(root, old)
    if (
        _identity(previous) != _identity(new)
        or d.native_key(previous, 0)[1:] != d.native_key(new, 0)[1:]
        or any(
            previous.get(k) != new.get(k)
            for k in ("current_state", "current_eef", "remaining_steps")
        )
        or d.sha(old["schema_path"]) != d.sha(event["schema_path"])
    ):
        raise ValueError(
            "Context retirement changed physical evidence, schema or candidate"
        )
    for item, slot in ((old, old_folder), (event, folder)):
        if (
            any(
                (slot / n).exists()
                for n in (
                    "staged.json",
                    "decision_attempt.json",
                    "relay_intent.json",
                    "relayed.json",
                    "control_contract_failure.json",
                )
            )
            or Path(item["decision_path"]).exists()
            or Path(item["delivered_path"]).exists()
        ):
            raise ValueError(
                "A submitted or uncertain decision cannot become a context resume"
            )
    prior_prepared = old_folder / "prepared.json"
    if prior_prepared.exists():
        p = d.read(prior_prepared)
        if (
            p["thread_id"] != active["thread_id"]
            or p["worker_id"] != worker
            or p["input_sha256"] != old["input_sha256"]
            or p["view_sha256"] != d.sha(old_folder / "view.json")
        ):
            raise ValueError("Retired evidence recipient or bytes changed")
    return dict(
        event_id=event["event_id"],
        retired_event_id=old_id,
        worker_id=worker,
        proof_kind="context_retirement",
        worker_thread_id=active["thread_id"],
        coordinator_thread_id=owner,
        input_sha256=event["input_sha256"],
        retired_input_sha256=old["input_sha256"],
        context_generation=event["context_generation"],
        physical_actions=0,
        prior_decision_disposition="not_executed",
    )


def request(root, event, worker, owner, first):
    from . import delegation as d

    value = proof(root, event, worker, owner)
    path = (
        Path(root)
        / "delegation/events"
        / event["event_id"]
        / "context_resume_pending.json"
    )
    if path.exists() and d.read(path) != value:
        raise ValueError("A different context-resume receipt already exists")
    atomic(path, value)
    return dict(
        needs_evidence_recovery=True,
        finished=False,
        worker_id=worker,
        event_id=first,
        current_event_id=event["event_id"],
        evidence_recovery=dict(
            kind="context_retired_unprepared"
            if value["proof_kind"] == "context_retirement"
            else "fresh_view_unprepared"
        ),
        physical_dispatch=False,
        instruction="Resume the same worker on this fresh native context; never replay the retired judgment",
    )


def resume(root, event, worker, owner, first, cursor, process):
    """Caller holds the original launch/decision locks and owns the old pump."""
    from . import delegation as d

    root = Path(root)
    folder = root / "delegation/events" / event["event_id"]
    directory = d.worker_directory(root, worker)
    marker = folder / "context_resume_pending.json"
    value = proof(root, event, worker, owner)
    if d.read(marker) != value:
        raise ValueError("Context resume proof changed or was already consumed")
    result = d.read(directory / "pump_result.json")
    if (
        not result.get("needs_evidence_recovery")
        or result.get("current_event_id") != event["event_id"]
        or process["owner"] != owner
        or process["event_id"] != first
    ):
        raise ValueError("Context resume has no matching completed pump")
    deadline = time.monotonic() + 10
    while d.process_alive(process):
        if time.monotonic() > deadline:
            raise ValueError("Old pump remains live; no parallel relay")
        time.sleep(0.05)
    if (
        proof(root, event, worker, owner) != value
        or d.read(directory / "pump_cursor.json") != cursor
        or d.read(directory / "pump_process.json") != process
    ):
        raise ValueError("Context resume binding changed during pump exit")
    after = datetime.now(timezone.utc).isoformat()
    assignment = d.read(folder / "assignment.json")
    assignment["lifecycle_after"] = after
    atomic(folder / "assignment.json", assignment)
    atomic(marker, dict(value, resumed_at=after))
    archive = directory / "pump_rounds" / ("context-" + secrets.token_hex(16))
    archive.mkdir(parents=True)
    for name in ("pump_process.json", "pump_result.json"):
        shutil.move(str(directory / name), str(archive / name))
    cursor.pop("next_metadata", None)
    cursor["phase"] = "awaiting_staged"
    atomic(directory / "pump_cursor.json", cursor)
    fact = {
        "context_retirement": "The host confirmed that automatic compaction retired the old judgment without submission or execution. ",
        "acknowledged_operation": "The host confirmed completion of the previous operation and its actual ACK interval; the current new judgment is unsubmitted. An ACK does not prove object-level success. ",
        "confirmed_native_rejection": "The host confirmed that the previous judgment was rejected before execution with zero physical actions; judge the new native correction view. ",
        "initial_unsubmitted_view": "The host confirmed that the initial current view has not been delivered/submitted and the physical step is still 0. ",
    }[value["proof_kind"]]
    task = (
        fact + "Preserve the original worker conversation, scene, subtask and NOTES. "
        "Read only the complete evidence for the current new ticket. Never reuse old approval or resend an old operation; do not guess host fields. "
        "Set max_output_tokens:32000 on the first functions.exec; run the command below with max_output_tokens:8000 to obtain JSON.source. "
        'Clear only the old tool-delivery cache store("bounded_worker_view",null), replace store("worker_helper",source), and immediately eval(source)(). '
        "After receiving the complete new view and images, finish a new judgment under the original schema. Never replay an old decision or compact proactively.\n"
        + d.worker_command(root, worker, event["event_id"])
    )
    return dict(
        worker_id=worker,
        event_id=first,
        current_event_id=event["event_id"],
        followup_task=task,
        physical_dispatch=False,
        same_conversation=True,
        recovery_kind="context_retirement_resume"
        if value["proof_kind"] == "context_retirement"
        else "fresh_view_delivery_resume",
    )
