"""Unsubmitted-worker evidence recovery never replays a control decision.

These are lifecycle/metadata tests. The public-delivery verifier is replaced
only in the explicit fresh-nonce staging test; no scene or native action runs.
"""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from event_trigger.launcher import delegation as d
from event_trigger.launcher.contract_view import digest
from event_trigger.launcher.local_channel import atomic


def stamp(seconds=0):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


@pytest.fixture
def pending(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    atomic(root / "config.json", dict(agent=dict(decision_mode="delegated_v2")))
    notes = root / "episode/agent/NOTES.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("Actual prior ACKs, not a predicted outcome.\n")
    monkeypatch.setenv("CODEX_THREAD_ID", "coordinator")
    monkeypatch.setattr(d, "coordinator", lambda root: d.identity())
    monkeypatch.setattr(d.DelegatedUsage, "refresh", lambda self: {})
    event_id = "local-0000"
    native = root / "events" / event_id
    packet = dict(
        episode_id="one-scene",
        request_id="exact-request",
        step_id=1959,
        owner="system0",
        system05=dict(instance_id="current-stage"),
        mixed_control=dict(entry_step_id=1900, goals=dict(left="press")),
    )
    atomic(native / "input.json", packet)
    schema = dict(
        type="object",
        properties=dict(
            decision=dict(
                type="object",
                properties=dict(
                    mode=dict(type="string", enum=["approve"]),
                    steps=dict(type="integer", minimum=1, maximum=32),
                ),
                required=["mode", "steps"],
                additionalProperties=False,
            )
        ),
        required=["decision"],
        additionalProperties=False,
    )
    atomic(native / "schema.json", schema)
    event = dict(
        event_id=event_id,
        index=0,
        request_id=packet["request_id"],
        step_id=1959,
        input_path=str(native / "input.json"),
        schema_path=str(native / "schema.json"),
        input_sha256=d.sha(native / "input.json"),
        context_generation=0,
        decision_path=str(native / "decision.json"),
        delivered_path=str(native / "delivered.json"),
    )
    atomic(native / "event.json", event)
    atomic(root / "current_event.json", event)
    atomic(
        native / "presentation_receipt.json",
        dict(
            native_input_sha256=event["input_sha256"],
            native_schema_sha256=digest(schema),
            event_id=event_id,
        ),
    )
    assignment = d.assign(root, event)
    worker = assignment["worker_id"]
    folder = root / "delegation/events" / event_id
    assignment["created_at"] = stamp(-10)
    atomic(folder / "assignment.json", assignment)
    active = d.read(root / "delegation/active_worker.json")
    active.update(
        thread_id="worker-thread",
        reviews=5,
        instruction_sent=["prior-complete-rules"],
        causal_anchor_sent=True,
        memory_through=1952,
    )
    atomic(root / "delegation/active_worker.json", active)
    atomic(
        folder / "view.json", dict(event_id=event_id, input=packet, exact="old-view")
    )
    prepared = dict(
        event_id=event_id,
        worker_id=worker,
        thread_id="worker-thread",
        input_sha256=event["input_sha256"],
        view_sha256=d.sha(folder / "view.json"),
        native_compactions=0,
        prepared_at=stamp(-5),
        images=[],
    )
    atomic(folder / "prepared.json", prepared)
    # A full refresh now requires a demonstrated public delivery defect rather
    # than merely a worker final. This fixture explicitly models that receipt.
    atomic(
        folder / "delivery_incomplete.json",
        dict(
            event_id=event_id,
            view_sha256=prepared["view_sha256"],
            error="Synthetic missing actual public image receipt",
        ),
    )
    slot = root / "delegation/agents/worker-thread"
    atomic(
        slot / "actor_binding.json",
        dict(thread_id="worker-thread", worker_id=worker, role="decision_worker"),
    )
    final_at = stamp(-2)
    atomic(
        slot / "controller_token_usage.json",
        dict(actor_finished_at=final_at, context_compaction_generation=0),
    )
    atomic(root / "ACK.json", dict(actual_ack=1959))
    atomic(root / "queue.json", dict(exact_pending_commands=[1, 2, 3, 4]))
    return SimpleNamespace(
        root=root,
        event=event,
        folder=folder,
        native=native,
        worker=worker,
        first=event_id,
        prepared=prepared,
        final_at=final_at,
        directory=root / "delegation/workers" / worker,
    )


def protected_bytes(p):
    paths = [
        Path(p.event["input_path"]),
        Path(p.event["schema_path"]),
        p.root / "current_event.json",
        p.native / "event.json",
        p.root / "ACK.json",
        p.root / "queue.json",
        p.root / "episode/agent/NOTES.md",
        p.root / "delegation/active_worker.json",
        p.folder / "assignment.json",
    ]
    return {str(path): (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}


def no_dispatch(p):
    assert not Path(p.event["decision_path"]).exists()
    assert not Path(p.event["delivered_path"]).exists()
    for name in (
        "staged.json",
        "decision_attempt.json",
        "relay_intent.json",
        "relayed.json",
    ):
        assert not (p.folder / name).exists()


def waiting_for_evidence(p):
    """Use the actual pump/run_pump path, without starting a process or motion."""
    result = d.run_pump(p.root, p.worker, p.first)
    assert Path(result["record_path"]) == p.directory / "pump_result.json"
    metadata = d.read(result["record_path"])
    assert metadata.get("needs_evidence_recovery") and not metadata["finished"]
    atomic(
        p.directory / "pump_process.json",
        dict(pid=99999999, start_ticks="0", owner="coordinator", event_id=p.first),
    )
    return metadata


def test_unsubmitted_worker_final_returns_recovery_not_native_failure(pending):
    p = pending
    before = protected_bytes(p)
    assert d.worker_finished(p.root, p.event, p.worker)
    first = waiting_for_evidence(p)
    assert first["current_event_id"] == p.event["event_id"]
    assert (
        d.pump(p.root, p.worker, p.first) == first
    )  # Idempotent read of the finished pump.
    assert (
        d.read(p.directory / "pump_cursor.json")["phase"] == "needs_evidence_recovery"
    )
    assert not (p.root / "delegation_failure.json").exists()
    assert not (p.directory / "pump_failure.json").exists()
    assert protected_bytes(p) == before
    no_dispatch(p)


def test_reported_fatal_preserves_diagnostic_and_holds_scene_without_evidence_retry(
    pending,
):
    import json

    p = pending
    (p.folder / "delivery_incomplete.json").unlink()
    source = p.root / "public-worker-session.jsonl"
    error = "Published prefix permits one command but native validation rejects it with no action."
    source.write_text(
        json.dumps(
            dict(
                timestamp=stamp(-3),
                type="response_item",
                payload=dict(
                    type="message",
                    role="assistant",
                    phase="final",
                    content=[
                        dict(
                            type="output_text",
                            text=json.dumps(
                                dict(
                                    status="fatal_error",
                                    event_id=p.event["event_id"],
                                    error=error,
                                )
                            ),
                        )
                    ],
                ),
            )
        )
        + "\n"
    )
    atomic(
        p.root / "delegation/agents/worker-thread/actor_binding.json",
        dict(
            thread_id="worker-thread",
            worker_id=p.worker,
            role="decision_worker",
            session_path=str(source),
        ),
    )
    before = protected_bytes(p)
    result = d.pump(p.root, p.worker, p.first)
    assert result["controller_blocked"] and result["evidence_blocked"]
    assert result["block_kind"] == "worker_reported_fatal"
    assert result["reported_error"] == error and error in result["reason"]
    assert result["scene_retained"] and not result["new_model_calls_allowed"]
    assert d.read(p.root / "status.json")["phase"] == "controller_blocked"
    assert protected_bytes(p) == before
    no_dispatch(p)
    assert not (p.root / "result.json").exists()


def test_public_missing_helper_reloads_same_worker_instead_of_blocking(pending):
    import json

    p = pending
    (p.folder / "delivery_incomplete.json").unlink()
    source = p.root / "actual-worker-session.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                dict(
                    timestamp=stamp(-3),
                    type="response_item",
                    payload=dict(
                        type="custom_tool_call",
                        call_id="lost-helper",
                        input='await eval(load("worker_helper"))({mode:"approve"});',
                    ),
                ),
                dict(
                    timestamp=stamp(-3),
                    type="response_item",
                    payload=dict(
                        type="custom_tool_call_output",
                        call_id="lost-helper",
                        output="TypeError: eval(...) is not a function",
                    ),
                ),
            )
        )
        + "\n"
    )
    atomic(
        p.root / "delegation/agents/worker-thread/actor_binding.json",
        dict(
            thread_id="worker-thread",
            worker_id=p.worker,
            role="decision_worker",
            session_path=str(source),
        ),
    )
    before = protected_bytes(p)
    metadata = waiting_for_evidence(p)
    assert metadata["evidence_recovery"]["kind"] == "helper_restore"
    restored = d.recover_evidence(p.root, p.worker, p.first)
    assert "--action worker-helper" in restored["followup_task"]
    assert "--recovery-token" in restored["followup_task"]
    assert (
        d.read(p.folder / "recovery.json")["tool_binding_error"]["call_id"]
        == "lost-helper"
    )
    assert not d.worker_finished(p.root, p.event, p.worker)
    assert not (p.root / "delegation/evidence_blocked.json").exists()
    assert protected_bytes(p) == before
    no_dispatch(p)


def test_recovery_retires_old_final_and_preserves_native_ticket_once(pending):
    p = pending
    waiting_for_evidence(p)
    before = protected_bytes(p)
    old_final = d.read(
        p.root / "delegation/agents/worker-thread/controller_token_usage.json"
    )
    result = d.recover_evidence(p.root, p.worker, p.first)
    recovery = d.read(p.folder / "recovery.json")
    prepared = d.read(p.folder / "prepared.json")
    assert result["physical_dispatch"] is False and result["worker_id"] == p.worker
    assert result["current_event_id"] == p.event["event_id"]
    assert "--action worker-helper" in result["followup_task"]
    assert "--recovery-token " + recovery["token"] in result["followup_task"]
    assert recovery["input_sha256"] == p.event["input_sha256"]
    assert recovery["phase"] == "awaiting_refresh" and len(recovery["token"]) == 32
    assert prepared["recovery_pending"] is True
    assert datetime.fromisoformat(prepared["prepared_at"]) > datetime.fromisoformat(
        p.final_at
    )
    assert not d.worker_finished(p.root, p.event, p.worker)
    assert (
        d.read(p.root / "delegation/agents/worker-thread/controller_token_usage.json")
        == old_final
    )
    assert protected_bytes(p) == before
    assert d.read(p.directory / "pump_cursor.json")["phase"] == "awaiting_staged"
    archive = p.directory / "pump_rounds" / recovery["token"]
    assert (archive / "pump_result.json").exists() and (
        archive / "pump_process.json"
    ).exists()
    assert not (p.directory / "pump_process.json").exists()
    no_dispatch(p)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)


def test_stale_late_decision_cannot_stage_then_fresh_nonce_can(pending, monkeypatch):
    p = pending
    waiting_for_evidence(p)
    d.recover_evidence(p.root, p.worker, p.first)
    token = d.read(p.folder / "recovery.json")["token"]
    old_sha = p.prepared["view_sha256"]
    calls = []

    def regenerated(root, worker, event_id, delivery_epoch=None):
        calls.append((root, worker, event_id, delivery_epoch))
        value = dict(
            event_id=event_id, input=d.read(p.event["input_path"]), nonce=delivery_epoch
        )
        atomic(p.folder / "view.json", value)
        fresh = dict(
            p.prepared, view_sha256=d.sha(p.folder / "view.json"), prepared_at=stamp()
        )
        atomic(p.folder / "prepared.json", fresh)
        return value

    monkeypatch.setattr(d, "_view", regenerated)
    monkeypatch.setenv("CODEX_THREAD_ID", "worker-thread")
    with pytest.raises(d.StaleView):
        d.decide(p.root, p.worker, p.first, dict(mode="approve", steps=4), old_sha)
    no_dispatch(p)
    with pytest.raises(d.StaleView):
        d.view(p.root, p.worker, p.first)
    with pytest.raises(d.StaleView):
        d.view(p.root, p.worker, p.first, recovery_token="wrong-nonce")
    assert not calls
    fresh = d.view(p.root, p.worker, p.first, recovery_token=token)
    assert fresh["nonce"] == token and len(calls) == 1
    assert d.read(p.folder / "recovery.json")["phase"] == "refreshed"
    active = d.read(p.root / "delegation/active_worker.json")
    assert active["reviews"] == 5 and active["instruction_sent"] == []
    assert active["memory_through"] == -1 and active["causal_anchor_sent"] is False
    assert not d.worker_finished(p.root, p.event, p.worker)
    new_sha = d.read(p.folder / "prepared.json")["view_sha256"]
    assert new_sha != old_sha
    with pytest.raises(ValueError):
        d.view(p.root, p.worker, p.first, recovery_token=token)
    assert len(calls) == 1  # A consumed nonce never regenerates another current view.
    with pytest.raises(d.StaleView):
        d.decide(p.root, p.worker, p.first, dict(mode="approve", steps=4), old_sha)
    assert not (p.root / "delegation_failure.json").exists()
    assert not (p.folder / "control_contract_failure.json").exists()
    from event_trigger.launcher import bounded_delivery

    monkeypatch.setattr(bounded_delivery, "verify", lambda *args: dict(complete=True))
    staged = d.decide(p.root, p.worker, p.first, dict(mode="approve", steps=4), new_sha)
    assert Path(staged["decision_path"]) == p.folder / "staged.json"
    assert d.read(staged["decision_path"])["view_sha256"] == new_sha
    assert not Path(p.event["decision_path"]).exists()  # Staging is not relay/dispatch.
    with pytest.raises(ValueError):
        d.view(p.root, p.worker, p.first, recovery_token=token)


@pytest.mark.parametrize(
    "marker",
    [
        "staged.json",
        "decision_attempt.json",
        "relay_intent.json",
        "control_contract_failure.json",
        "recovery.json",
        "native_decision",
        "native_delivered",
    ],
)
def test_recovery_rejects_any_submission_or_uncertain_execution(pending, marker):
    p = pending
    waiting_for_evidence(p)
    path = {
        "native_decision": Path(p.event["decision_path"]),
        "native_delivered": Path(p.event["delivered_path"]),
    }.get(marker, p.folder / marker)
    atomic(path, dict(execution_uncertain=True))
    before = protected_bytes(p)
    original_prepared = (p.folder / "prepared.json").read_bytes()
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)
    assert protected_bytes(p) == before
    assert (p.folder / "prepared.json").read_bytes() == original_prepared
    assert path.exists()


@pytest.mark.parametrize(
    "marker",
    [
        "cancel_requested.json",
        "operator_cancelled.json",
        "result.json",
        "failure.json",
        "delegation_failure.json",
    ],
)
def test_ended_or_cancelled_attempt_cannot_recover(pending, marker):
    p = pending
    waiting_for_evidence(p)
    atomic(p.root / marker, dict(reason="operator-or-native-end"))
    before = protected_bytes(p)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)
    assert not (p.folder / "recovery.json").exists()
    assert protected_bytes(p) == before
    no_dispatch(p)


@pytest.mark.parametrize(
    "damage",
    [
        "coordinator",
        "first_event",
        "current_event",
        "native_input",
        "assignment_owner",
        "assignment_worker",
        "prior_result",
        "current_step",
        "current_request",
    ],
)
def test_recovery_requires_same_owner_current_ticket_and_native_hash(
    pending, monkeypatch, damage
):
    p = pending
    waiting_for_evidence(p)
    first = p.first
    if damage == "coordinator":
        monkeypatch.setenv("CODEX_THREAD_ID", "another-owner")
    elif damage == "first_event":
        first = "local-9999"
    elif damage == "current_event":
        atomic(p.root / "current_event.json", dict(p.event, event_id="local-9999"))
    elif damage in ("current_step", "current_request"):
        changed = dict(p.event)
        changed["step_id" if damage == "current_step" else "request_id"] = (
            1960 if damage == "current_step" else "another-request"
        )
        atomic(p.root / "current_event.json", changed)
    elif damage == "native_input":
        atomic(p.event["input_path"], dict(other_candidate=True))
    elif damage in ("assignment_owner", "assignment_worker"):
        assignment = d.read(p.folder / "assignment.json")
        assignment[
            "coordinator_thread_id" if damage == "assignment_owner" else "worker_id"
        ] = "another-owner"
        atomic(p.folder / "assignment.json", assignment)
    else:
        atomic(
            p.directory / "pump_result.json",
            dict(error="not a confirmed evidence request"),
        )
    before = protected_bytes(p)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, first)
    assert not (p.folder / "recovery.json").exists()
    assert protected_bytes(p) == before
    no_dispatch(p)


@pytest.mark.parametrize("damage", ["owner", "first_event"])
def test_recovery_requires_matching_process_owner_and_window(pending, damage):
    p = pending
    waiting_for_evidence(p)
    process = d.read(p.directory / "pump_process.json")
    process["owner" if damage == "owner" else "event_id"] = "different-window-owner"
    atomic(p.directory / "pump_process.json", process)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)
    assert not (p.folder / "recovery.json").exists()
    no_dispatch(p)


def test_reused_pid_does_not_count_as_the_old_pump(pending):
    p = pending
    waiting_for_evidence(p)
    fields = (
        (Path("/proc") / str(os.getpid()) / "stat")
        .read_text()
        .rsplit(")", 1)[1]
        .split()
    )
    live = dict(
        pid=os.getpid(), start_ticks=fields[19], owner="coordinator", event_id=p.first
    )
    assert d.process_alive(live)
    reused = dict(live, start_ticks=str(int(fields[19]) + 1))
    assert not d.process_alive(reused)
    atomic(p.directory / "pump_process.json", reused)
    assert d.recover_evidence(p.root, p.worker, p.first)["physical_dispatch"] is False
    no_dispatch(p)


@pytest.mark.parametrize(
    "marker",
    [
        "decision_attempt.json",
        "control_contract_failure.json",
        "relay_intent.json",
        "native_decision",
        "native_delivered",
    ],
)
def test_worker_final_after_control_attempt_is_fatal_never_readonly_recovery(
    pending, marker
):
    p = pending
    path = {
        "native_decision": Path(p.event["decision_path"]),
        "native_delivered": Path(p.event["delivered_path"]),
    }.get(marker, p.folder / marker)
    atomic(path, dict(uncertain=True))
    d.run_pump(p.root, p.worker, p.first)
    result = d.read(p.directory / "pump_result.json")
    assert "error" in result and not result.get("needs_evidence_recovery")
    assert (p.root / "delegation_failure.json").exists()
    assert not (p.folder / "staged.json").exists()


def test_new_final_after_refreshed_prepare_is_seen_but_old_final_is_ignored(pending):
    p = pending
    assert d.worker_finished(p.root, p.event, p.worker)
    atomic(p.folder / "prepared.json", dict(p.prepared, prepared_at=stamp()))
    assert not d.worker_finished(p.root, p.event, p.worker)
    snapshot = p.root / "delegation/agents/worker-thread/controller_token_usage.json"
    atomic(snapshot, dict(actor_finished_at=stamp(1)))
    assert d.worker_finished(p.root, p.event, p.worker)


@pytest.mark.parametrize(
    "damage",
    [
        "active_worker",
        "active_thread",
        "prepared_worker",
        "prepared_thread",
        "prepared_event",
        "prepared_view",
        "prepared_input",
    ],
)
def test_recovery_rejects_changed_actual_worker_or_prepared_evidence(pending, damage):
    p = pending
    waiting_for_evidence(p)
    path = (
        p.root / "delegation/active_worker.json"
        if damage.startswith("active_")
        else p.folder / "prepared.json"
    )
    value = d.read(path)
    field = {
        "active_worker": "worker_id",
        "active_thread": "thread_id",
        "prepared_worker": "worker_id",
        "prepared_thread": "thread_id",
        "prepared_event": "event_id",
        "prepared_view": "view_sha256",
        "prepared_input": "input_sha256",
    }[damage]
    value[field] = "changed-binding"
    atomic(path, value)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)
    assert not (p.folder / "recovery.json").exists()
    no_dispatch(p)


def test_recovery_never_accepts_changed_native_schema(pending):
    p = pending
    waiting_for_evidence(p)
    schema = d.read(p.event["schema_path"])
    schema["properties"]["decision"]["properties"]["steps"]["maximum"] = 64
    atomic(p.event["schema_path"], schema)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)
    assert not (p.folder / "recovery.json").exists()
    no_dispatch(p)


@pytest.mark.parametrize("damage", ["cancel", "current", "native_input"])
def test_pump_exit_wait_revalidates_cancel_and_native_ticket(
    pending, monkeypatch, damage
):
    p = pending
    waiting_for_evidence(p)

    def exiting(process):
        if damage == "cancel":
            atomic(
                p.root / "cancel_requested.json",
                dict(reason="Operator cancelled while old pump exited"),
            )
        elif damage == "current":
            atomic(p.root / "current_event.json", dict(p.event, event_id="local-9999"))
        else:
            atomic(p.event["input_path"], dict(changed_while_old_pump_exited=True))
        return False

    monkeypatch.setattr(d, "process_alive", exiting)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)
    assert not (p.folder / "recovery.json").exists()
    no_dispatch(p)


def test_live_owning_pump_timeout_does_not_create_second_window(pending, monkeypatch):
    p = pending
    waiting_for_evidence(p)
    monkeypatch.setattr(d, "process_alive", lambda process: True)
    times = iter([0, 11])
    monkeypatch.setattr(d.time, "monotonic", lambda: next(times))
    with pytest.raises(ValueError, match="still live"):
        d.recover_evidence(p.root, p.worker, p.first)
    assert not (p.folder / "recovery.json").exists()
    no_dispatch(p)


def test_cancelled_final_waits_for_native_end_instead_of_requesting_recovery(pending):
    p = pending
    atomic(p.root / "cancel_requested.json", dict(reason="operator request"))
    atomic(
        p.root / "result.json",
        dict(termination_reason="operator_cancelled", native_success=False),
    )
    result = d.pump(p.root, p.worker, p.first)
    assert result["finished"] is True and not result.get("needs_evidence_recovery")
    assert not (p.folder / "recovery.json").exists()
    assert not (p.root / "delegation_failure.json").exists()
    no_dispatch(p)
