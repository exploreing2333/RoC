"""Post-compaction assignment can precede fresh delivery, without losing its worker."""

from copy import deepcopy
from pathlib import Path
import json
import pytest
from event_trigger.launcher import delegation as d, context_resume as ctx
from event_trigger.launcher.local_channel import atomic
from test_evidence_recovery import pending, stamp, no_dispatch


@pytest.fixture
def refreshed(pending):
    p = pending
    config = d.read(p.root / "config.json")
    config["agent"]["delegation"] = {"worker_lifetime": "subtask"}
    atomic(p.root / "config.json", config)
    old = d.read(p.event["input_path"])
    old.update(
        current_state=[0.0] * 14,
        current_eef={"left": {"position": [0, 0, 1]}},
        remaining_steps=50,
        system0_proposal={
            "proposal_id": "same-candidate",
            "action_sha256": "same-commands",
        },
    )
    atomic(Path(p.event["input_path"]), old)
    p.event["input_sha256"] = d.sha(p.event["input_path"])
    atomic(p.native / "event.json", p.event)
    prepared = d.read(p.folder / "prepared.json")
    prepared["input_sha256"] = p.event["input_sha256"]
    atomic(p.folder / "prepared.json", prepared)
    old_assignment = d.read(p.folder / "assignment.json")
    old_assignment["input_sha256"] = p.event["input_sha256"]
    atomic(p.folder / "assignment.json", old_assignment)
    atomic(
        p.native / "retired.json",
        dict(
            event_id=p.first,
            index=0,
            context_generation=1,
            physical_actions=0,
            decision_received=False,
            disposition="not_executed",
        ),
    )
    packet = deepcopy(old)
    packet["context_refresh"] = dict(
        context_generation=1,
        retired_event_id=p.first,
        physical_actions=0,
        prior_decision_disposition="not_executed",
    )
    new_folder = p.root / "events/local-0001"
    atomic(new_folder / "input.json", packet)
    atomic(new_folder / "schema.json", d.read(p.event["schema_path"]))
    new = dict(
        p.event,
        event_id="local-0001",
        index=1,
        context_generation=1,
        input_path=str(new_folder / "input.json"),
        schema_path=str(new_folder / "schema.json"),
        input_sha256=d.sha(new_folder / "input.json"),
        decision_path=str(new_folder / "decision.json"),
        delivered_path=str(new_folder / "delivered.json"),
    )
    atomic(new_folder / "event.json", new)
    atomic(p.root / "current_event.json", new)
    assignment = d.assign(p.root, new)
    assert assignment["worker_id"] == p.worker and assignment["reuse_worker"]
    assignment["created_at"] = stamp(-3)
    atomic(p.root / "delegation/events/local-0001/assignment.json", assignment)
    cursor = dict(
        coordinator_thread_id="coordinator",
        first_event_id=p.first,
        event_id=new["event_id"],
        phase="awaiting_staged",
    )
    atomic(p.directory / "pump_cursor.json", cursor)
    atomic(
        p.directory / "pump_process.json",
        dict(pid=99999999, start_ticks="0", owner="coordinator", event_id=p.first),
    )
    p.fresh = new
    p.fresh_folder = p.root / "delegation/events/local-0001"
    return p


def protected(p):
    paths = [
        Path(p.event["input_path"]),
        Path(p.event["schema_path"]),
        Path(p.fresh["input_path"]),
        Path(p.fresh["schema_path"]),
        p.root / "current_event.json",
        p.root / "ACK.json",
        p.root / "queue.json",
        p.root / "episode/agent/NOTES.md",
    ]
    return {str(f): f.read_bytes() for f in paths}


def test_finished_old_worker_before_new_prepare_routes_to_same_conversation_resume(
    refreshed,
):
    p = refreshed
    before = protected(p)
    assert d.worker_finished(p.root, p.fresh, p.worker)
    result = d.run_pump(p.root, p.worker, p.first)
    metadata = d.read(result["record_path"])
    assert (
        metadata["needs_evidence_recovery"]
        and metadata["current_event_id"] == p.fresh["event_id"]
    )
    assert metadata["evidence_recovery"]["kind"] == "context_retired_unprepared"
    assert not (
        p.fresh_folder / "prepared.json"
    ).exists()  # The host never fabricates delivery.
    recovery = d.recover_evidence(p.root, p.worker, p.first)
    assert recovery["same_conversation"] and recovery["physical_dispatch"] is False
    assert (
        recovery["worker_id"] == p.worker
        and recovery["recovery_kind"] == "context_retirement_resume"
    )
    assert "--event local-0001" in recovery["followup_task"]
    assert 'store("bounded_worker_view",null)' in recovery["followup_task"]
    assert not d.worker_finished(
        p.root, p.fresh, p.worker
    )  # Old final cannot end fresh delivery.
    assert (
        d.read(p.root / "delegation/active_worker.json")["thread_id"] == "worker-thread"
    )
    assert protected(p) == before
    assert not (p.fresh_folder / "prepared.json").exists()
    no_dispatch(p)
    assert not Path(p.fresh["decision_path"]).exists()
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)


@pytest.fixture
def after_ack(refreshed):
    p = refreshed
    packet = d.read(p.fresh["input_path"])
    packet.pop("context_refresh")
    packet.update(
        request_id="new-request",
        step_id=p.event["step_id"] + 3,
        current_eef={"left": {"position": [0, 0, 0.98]}},
    )
    atomic(Path(p.fresh["input_path"]), packet)
    p.fresh.update(
        request_id="new-request",
        step_id=packet["step_id"],
        context_generation=0,
        input_sha256=d.sha(p.fresh["input_path"]),
    )
    atomic(Path(p.fresh["input_path"]).parent / "event.json", p.fresh)
    atomic(p.root / "current_event.json", p.fresh)
    active = d.read(p.root / "delegation/active_worker.json")
    active["accepted_event_ids"] = [p.first]
    atomic(p.root / "delegation/active_worker.json", active)
    staged = dict(
        worker_id=p.worker,
        worker_thread_id="worker-thread",
        event_id=p.first,
        input_sha256=p.event["input_sha256"],
        decision=dict(mode="approve", steps=4),
    )
    atomic(p.folder / "staged.json", staged)
    receipt = dict(
        worker_id=p.worker,
        coordinator_thread_id="coordinator",
        evidence_recipient_thread_id="worker-thread",
        staged_sha256=d.sha(p.folder / "staged.json"),
    )
    atomic(Path(p.event["delivered_path"]), receipt)
    atomic(p.folder / "relayed.json", receipt)
    atomic(Path(p.event["decision_path"]), dict(decision=staged["decision"]))
    p.operation = p.root / "private/controller/decision_0000.json"
    atomic(
        p.operation,
        dict(
            turn_id=p.first,
            status="completed",
            decision=staged["decision"],
            bound_response=dict(request_id=p.event["request_id"]),
            physical_before=p.event["step_id"],
            physical_after=p.fresh["step_id"],
            physical_actions=3,
        ),
    )
    return p


def test_confirmed_shorter_ack_resumes_only_new_view_in_same_worker(after_ack):
    p = after_ack
    before = protected(p)
    old = p.operation.read_bytes()
    result = d.run_pump(p.root, p.worker, p.first)
    assert (
        d.read(result["record_path"])["evidence_recovery"]["kind"]
        == "fresh_view_unprepared"
    )
    proof = d.read(p.fresh_folder / "context_resume_pending.json")
    assert (
        proof["previous_physical_actions"] == 3
    )  # Requested four, actually executed three.
    recovery = d.recover_evidence(p.root, p.worker, p.first)
    assert (
        recovery["recovery_kind"] == "fresh_view_delivery_resume"
        and recovery["same_conversation"]
    )
    assert not d.worker_finished(p.root, p.fresh, p.worker)
    assert protected(p) == before and p.operation.read_bytes() == old
    assert not Path(p.fresh["decision_path"]).exists()


@pytest.mark.parametrize(
    "damage",
    [
        "dispatching",
        "unknown",
        "wrong_worker",
        "wrong_owner",
        "wrong_recipient",
        "wrong_sha",
        "wrong_decision",
        "wrong_request",
        "wrong_count",
        "new_submission",
    ],
)
def test_fresh_delivery_never_repairs_uncertain_or_misbound_operation(
    after_ack, damage
):
    p = after_ack
    if damage == "new_submission":
        atomic(p.fresh_folder / "decision_attempt.json", dict(uncertain=True))
    elif damage in ("wrong_worker", "wrong_owner", "wrong_recipient", "wrong_sha"):
        v = d.read(p.folder / "relayed.json")
        v[
            dict(
                wrong_worker="worker_id",
                wrong_owner="coordinator_thread_id",
                wrong_recipient="evidence_recipient_thread_id",
                wrong_sha="staged_sha256",
            )[damage]
        ] = "wrong"
        atomic(p.folder / "relayed.json", v)
    else:
        v = d.read(p.operation)
        if damage in ("dispatching", "unknown"):
            v["status"] = damage
        elif damage == "wrong_count":
            v["physical_actions"] = 4
        elif damage == "wrong_decision":
            v["decision"]["steps"] = 5
        elif damage == "wrong_request":
            v["bound_response"]["request_id"] = "wrong"
        atomic(p.operation, v)
    with pytest.raises(ValueError):
        ctx.request(p.root, p.fresh, p.worker, "coordinator", p.first)
    assert not (p.fresh_folder / "context_resume_pending.json").exists()


def test_registered_worker_can_receive_unsubmitted_initial_view(pending):
    p = pending
    config = d.read(p.root / "config.json")
    config["agent"]["delegation"] = {"worker_lifetime": "subtask"}
    atomic(p.root / "config.json", config)
    p.event["step_id"] = 0
    atomic(p.native / "event.json", p.event)
    atomic(p.root / "current_event.json", p.event)
    active = d.read(p.root / "delegation/active_worker.json")
    active.update(reviews=0, accepted_event_ids=[])
    atomic(p.root / "delegation/active_worker.json", active)
    (p.folder / "prepared.json").unlink()
    assert (
        ctx.proof(p.root, p.event, p.worker, "coordinator")["proof_kind"]
        == "initial_unsubmitted_view"
    )


def test_confirmed_zero_action_native_rejection_preserves_original_ticket(after_ack):
    p = after_ack
    packet = d.read(p.event["input_path"])
    packet["validation_correction"] = {"physical_actions": 0}
    atomic(Path(p.fresh["input_path"]), packet)
    p.fresh.update(
        request_id=p.event["request_id"],
        step_id=p.event["step_id"],
        input_sha256=d.sha(p.fresh["input_path"]),
    )
    atomic(Path(p.fresh["input_path"]).parent / "event.json", p.fresh)
    atomic(p.root / "current_event.json", p.fresh)
    v = d.read(p.operation)
    v.update(
        status="rejected_before_execution",
        physical_after=p.event["step_id"],
        physical_actions=0,
    )
    atomic(p.operation, v)
    assert (
        ctx.proof(p.root, p.fresh, p.worker, "coordinator")["proof_kind"]
        == "confirmed_native_rejection"
    )


@pytest.mark.parametrize(
    "damage",
    [
        "executed",
        "decision_received",
        "wrong_disposition",
        "old_generation",
        "changed_candidate",
        "changed_eef",
        "changed_schema",
        "wrong_worker",
        "old_submission",
        "new_submission",
        "no_retirement",
        "terminal",
        "wrong_owner",
    ],
)
def test_only_exact_confirmed_unexecuted_retirement_can_resume(refreshed, damage):
    p = refreshed
    if damage in (
        "executed",
        "decision_received",
        "wrong_disposition",
        "old_generation",
    ):
        f = p.native / "retired.json"
        v = d.read(f)
        v.update(
            {
                "executed": {"physical_actions": 1},
                "decision_received": {"decision_received": True},
                "wrong_disposition": {"disposition": "uncertain"},
                "old_generation": {"context_generation": 0},
            }[damage]
        )
        atomic(f, v)
    elif damage in ("changed_candidate", "changed_eef"):
        v = d.read(p.fresh["input_path"])
        if damage == "changed_candidate":
            v["system0_proposal"]["proposal_id"] = "different"
        else:
            v["current_eef"]["left"]["position"][2] = 0.99
        atomic(Path(p.fresh["input_path"]), v)
        p.fresh["input_sha256"] = d.sha(p.fresh["input_path"])
        atomic(Path(p.fresh["input_path"]).parent / "event.json", p.fresh)
        atomic(p.root / "current_event.json", p.fresh)
    elif damage == "changed_schema":
        atomic(Path(p.fresh["schema_path"]), {"different": True})
    elif damage in ("wrong_worker", "wrong_owner"):
        f = p.fresh_folder / "assignment.json"
        v = d.read(f)
        v["worker_id" if damage == "wrong_worker" else "coordinator_thread_id"] = (
            "another"
        )
        atomic(f, v)
    elif damage == "old_submission":
        atomic(p.folder / "decision_attempt.json", {"uncertain": True})
    elif damage == "new_submission":
        atomic(p.fresh_folder / "staged.json", {"uncertain": True})
    elif damage == "no_retirement":
        (p.native / "retired.json").unlink()
    elif damage == "terminal":
        atomic(p.root / "result.json", {"native_success": False})
    with pytest.raises((ValueError, FileNotFoundError)):
        ctx.request(p.root, p.fresh, p.worker, "coordinator", p.first)
    assert not (p.fresh_folder / "context_resume_pending.json").exists()
    assert not Path(p.fresh["decision_path"]).exists()


@pytest.mark.parametrize(
    "reason,early,approved,expected",
    [
        ("native_horizon", False, False, True),
        ("agent_approved_task_complete", True, True, True),
        ("agent_approved_task_complete", True, False, False),
        ("host_exception_incomplete", True, False, False),
        ("gpt_token_budget_exhausted", True, False, False),
        ("operator_cancelled", True, False, False),
    ],
)
def test_scorable_normal_terminal_outcome_does_not_fabricate_success(
    reason, early, approved, expected
):
    from event_trigger.evaluation.outcomes import completed_result

    result = dict(
        native_success=False,
        reason=reason,
        early_stopped=early,
        agent_approved_task_complete=approved,
        task_completion_review=dict(
            entire_task_complete=approved,
            agent_approved_task_complete=approved,
            native_success=False,
        ),
    )
    assert completed_result(result) is expected
    assert result["native_success"] is False
