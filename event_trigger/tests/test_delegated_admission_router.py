"""Model-call admission, deterministic episode routing and narrow evidence recovery."""

from copy import deepcopy
from datetime import datetime, timezone, timedelta
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from event_trigger.launcher import delegation as d, episode_router as router
from event_trigger.launcher import delegated_budget as budget
from event_trigger.launcher.local_channel import atomic
from event_trigger.launcher.delegated_usage import DelegatedUsage
from event_trigger.paths import PROJECT_ROOT
from test_evidence_recovery import (
    pending,
    waiting_for_evidence,
    no_dispatch,
    protected_bytes,
    stamp,
)
from test_correction_transaction import correction


def test_no_budget_is_readonly_and_does_not_collect_or_require_actor_bindings(
    tmp_path, monkeypatch
):
    def forbidden(*a):
        raise AssertionError("An unconfigured budget must not mutate accounting")

    monkeypatch.setattr(DelegatedUsage, "refresh", forbidden)
    assert budget.admit(tmp_path, "current_view")["allowed"]
    atomic(tmp_path / "config.json", {"agent": {"max_total_tokens": 0}})
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert budget.require_admission(tmp_path, "evidence_query")["allowed"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("snapshot,unique", [(950000, 900000), (900000, 950000)])
def test_admission_reserves_closeout_and_inflight_without_billing_estimates(
    tmp_path, snapshot, unique
):
    atomic(tmp_path / "config.json", dict(agent=dict(max_total_tokens=1000000)))
    atomic(
        tmp_path / "controller_token_usage.json",
        dict(
            usage=dict(total_tokens=unique),
            cumulative_snapshot_sum=dict(total_tokens=snapshot),
            agents=[
                dict(
                    role="decision_worker",
                    last_usage=dict(last=dict(input_tokens=40000, total_tokens=41000)),
                )
            ],
        ),
    )
    usage_before = (tmp_path / "controller_token_usage.json").read_bytes()
    with pytest.raises(budget.BudgetAdmissionBlocked) as stopped:
        budget.require_admission(tmp_path, "next_worker", refresh=False)
    receipt = stopped.value.receipt
    assert receipt["observed_total_tokens"] == 950000
    assert (
        receipt["closeout_reserve_tokens"] == 200000
        and receipt["inflight_reserve_tokens"] == 82000
    )
    assert receipt["estimated_next_response_tokens"] == 52096
    assert not receipt["provider_hard_cap"]
    assert (tmp_path / "controller_token_usage.json").read_bytes() == usage_before
    assert d.read(tmp_path / "delegation/budget_admission_stop.json") == receipt


def test_admission_uses_actual_role_input_and_allows_sufficient_headroom(tmp_path):
    atomic(tmp_path / "config.json", dict(agent=dict(max_total_tokens=12000000)))
    atomic(
        tmp_path / "controller_token_usage.json",
        dict(
            usage=dict(total_tokens=1000000),
            agents=[
                dict(
                    role="coordinator",
                    last_usage=dict(last=dict(input_tokens=30000, total_tokens=30500)),
                ),
                dict(
                    role="decision_worker",
                    last_usage=dict(last=dict(input_tokens=85000, total_tokens=86000)),
                ),
            ],
        ),
    )
    assert (
        budget.admit(tmp_path, "worker", refresh=False)[
            "estimated_next_response_tokens"
        ]
        == 106096
    )
    parent = budget.admit(tmp_path, "spawn", role="coordinator", refresh=False)
    assert parent["allowed"] and parent["estimated_next_response_tokens"] == 40096
    assert not (tmp_path / "delegation/budget_admission_stop.json").exists()


def test_episode_router_automatically_launches_and_collects_two_windows(
    tmp_path, monkeypatch
):
    first = dict(
        finished=False,
        worker_id="worker-0000",
        event_id="local-0000",
        worker_task="first",
    )
    second = dict(
        finished=False,
        worker_id="worker-0001",
        event_id="local-0012",
        worker_task="second",
    )
    terminal = dict(finished=True, record_path="native-result")
    monkeypatch.setattr(d, "coordinator", lambda root: "same-coordinator")
    monkeypatch.setattr(d, "step", lambda root: deepcopy(first))
    operations = []
    monkeypatch.setattr(
        d, "launch_pump", lambda root, w, e: operations.append(("launch", w, e))
    )

    def collect(root, worker, event):
        operations.append(("collect", worker, event))
        return deepcopy(second if worker == "worker-0000" else terminal)

    monkeypatch.setattr(d, "collect_pump", collect)
    assert router.run(tmp_path) == terminal
    assert operations == [
        ("launch", "worker-0000", "local-0000"),
        ("collect", "worker-0000", "local-0000"),
        ("launch", "worker-0001", "local-0012"),
        ("collect", "worker-0001", "local-0012"),
    ]
    messages = [
        d.read(p)
        for p in sorted((tmp_path / "delegation/router/messages").glob("*.json"))
    ]
    assert [m["routing_sequence"] for m in messages] == [0, 1, 2]
    assert messages[1]["completed_worker_id"] == "worker-0000"
    assert messages[2]["completed_first_event_id"] == "local-0012"
    assert not list(tmp_path.glob("**/decision.json"))


def test_episode_metadata_has_exact_previous_window_and_single_consumption(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(d, "identity", lambda: "coordinator")
    monkeypatch.setattr(
        router, "launch", lambda root: dict(owner="coordinator", pid=1, start_ticks="x")
    )
    router._publish(
        tmp_path, dict(worker_id="worker-0000", event_id="local-0000", finished=False)
    )
    router._publish(
        tmp_path,
        dict(worker_id="worker-0001", event_id="local-0012", finished=False),
        dict(worker_id="worker-0000", event_id="local-0000"),
    )
    assert router.next_metadata(tmp_path)["worker_id"] == "worker-0000"
    with pytest.raises(ValueError, match="exact worker/window"):
        router.next_metadata(tmp_path, "wrong-worker", "local-0000")
    assert (
        router.next_metadata(tmp_path, "worker-0000", "local-0000")["worker_id"]
        == "worker-0001"
    )
    assert (
        d.read(tmp_path / "delegation/router/coordinator_cursor.json")["next_sequence"]
        == 2
    )


def test_router_failure_is_not_restarted_or_replayed(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "coordinator", lambda root: "owner")
    atomic(
        tmp_path / "delegation/router/process.json",
        dict(owner="owner", pid=99999999, start_ticks="0"),
    )
    with pytest.raises(RuntimeError, match="never restart or replay"):
        router.launch(tmp_path)
    DelegatedUsage(tmp_path).refresh()
    assert (
        d.read(tmp_path / "delegation_failure.json")["error"]
        == "Owning episode router disappeared"
    )


@pytest.mark.parametrize(
    "interruption", ["before_receipt", "before_cursor", "after_cursor"]
)
def test_interrupted_metadata_delivery_returns_same_window_once(
    tmp_path, monkeypatch, interruption
):
    monkeypatch.setattr(d, "identity", lambda: "coordinator")
    monkeypatch.setattr(
        router, "launch", lambda root: dict(owner="coordinator", pid=1, start_ticks="x")
    )
    router._publish(
        tmp_path, dict(worker_id="worker-0000", event_id="local-0000", finished=False)
    )
    router._publish(
        tmp_path,
        dict(worker_id="worker-0001", event_id="local-0012", finished=False),
        dict(worker_id="worker-0000", event_id="local-0000"),
    )
    real_atomic = router.atomic
    interrupted = False

    def terminate(path, value):
        nonlocal interrupted
        is_receipt = path.parent.name == "delivery_receipts"
        is_cursor = path.name == "coordinator_cursor.json"
        if not interrupted and (
            (interruption == "before_receipt" and is_receipt)
            or (interruption in ("before_cursor", "after_cursor") and is_cursor)
        ):
            interrupted = True
            if interruption == "after_cursor":
                real_atomic(path, value)
            raise InterruptedError("Confirmed synthetic transport termination")
        real_atomic(path, value)

    monkeypatch.setattr(router, "atomic", terminate)
    token = "a" * 32
    with pytest.raises(InterruptedError):
        router.next_metadata(
            tmp_path, request_token=token, request_kind="coordinator-resume"
        )
    first = router.next_metadata(
        tmp_path, request_token=token, request_kind="coordinator-resume"
    )
    assert first["worker_id"] == "worker-0000"
    assert (
        router.next_metadata(
            tmp_path, request_token=token, request_kind="coordinator-resume"
        )
        == first
    )
    assert (
        d.read(tmp_path / "delegation/router/coordinator_cursor.json")["next_sequence"]
        == 1
    )
    assert (
        router.next_metadata(
            tmp_path, "worker-0000", "local-0000", request_token="b" * 32
        )["worker_id"]
        == "worker-0001"
    )
    with pytest.raises(ValueError, match="stale"):
        router.next_metadata(
            tmp_path, request_token=token, request_kind="coordinator-resume"
        )
    assert (
        d.read(tmp_path / "delegation/router/coordinator_cursor.json")["next_sequence"]
        == 2
    )
    assert not list(tmp_path.glob("**/decision.json"))


@pytest.mark.parametrize("changed", ["owner", "window", "kind", "invalid_token"])
def test_routing_receipt_cannot_change_owner_window_or_operation(
    tmp_path, monkeypatch, changed
):
    monkeypatch.setattr(d, "identity", lambda: "coordinator")
    monkeypatch.setattr(
        router, "launch", lambda root: dict(owner="coordinator", pid=1, start_ticks="x")
    )
    router._publish(
        tmp_path, dict(worker_id="worker-0000", event_id="local-0000", finished=False)
    )
    kwargs = dict(request_token="a" * 32, request_kind="coordinator-resume")
    router.next_metadata(tmp_path, **kwargs)
    if changed == "owner":
        monkeypatch.setattr(d, "identity", lambda: "other")
    if changed == "window":
        kwargs.update(worker="other", first_event="local-0099")
    if changed == "kind":
        kwargs["request_kind"] = "router-next"
    if changed == "invalid_token":
        kwargs["request_token"] = "../other"
    with pytest.raises(ValueError):
        router.next_metadata(tmp_path, **kwargs)
    assert (
        d.read(tmp_path / "delegation/router/coordinator_cursor.json")["next_sequence"]
        == 1
    )
    assert not list(tmp_path.glob("**/decision.json"))


def test_concurrent_duplicate_metadata_request_consumes_one_window(
    tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(d, "identity", lambda: "coordinator")
    monkeypatch.setattr(
        router, "launch", lambda root: dict(owner="coordinator", pid=1, start_ticks="x")
    )
    router._publish(
        tmp_path, dict(worker_id="worker-0000", event_id="local-0000", finished=False)
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [
            pool.submit(router.next_metadata, tmp_path, request_token="c" * 32)
            for _ in range(2)
        ]
        results = [call.result(timeout=5) for call in calls]
    assert results[0] == results[1]
    assert (
        d.read(tmp_path / "delegation/router/coordinator_cursor.json")["next_sequence"]
        == 1
    )
    assert (
        len(list((tmp_path / "delegation/router/delivery_receipts").glob("*.json")))
        == 1
    )
    assert not list(tmp_path.glob("**/decision.json"))


def test_interrupted_first_router_launch_cannot_spawn_a_second_process(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(d, "coordinator", lambda root: "owner")
    starts = []

    def unconfirmed_start(*args, **kwargs):
        starts.append(args)
        raise InterruptedError("Process creation receipt was lost")

    monkeypatch.setattr(router.subprocess, "Popen", unconfirmed_start)
    with pytest.raises(InterruptedError):
        router.launch(tmp_path)
    with pytest.raises(RuntimeError, match="no confirmed process receipt"):
        router.launch(tmp_path)
    assert len(starts) == 1
    assert not (tmp_path / "delegation/router/process.json").exists()
    assert not list(tmp_path.glob("**/decision.json"))


def public_request(p, query):
    (p.folder / "delivery_incomplete.json").unlink(missing_ok=True)
    source = p.root / "public-final.jsonl"
    final = dict(status="needs_evidence", event_id=p.event["event_id"], query=query)
    source.write_text(
        json.dumps(
            dict(
                timestamp=p.final_at,
                type="response_item",
                payload=dict(
                    type="message",
                    role="assistant",
                    phase="final_answer",
                    content=[dict(type="output_text", text=json.dumps(final))],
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
    return source


@pytest.mark.parametrize(
    "query",
    [
        dict(
            kind="fields",
            fields=["press_motion_constraints", "candidate_motion_columns"],
        ),
        dict(kind="history", steps=[3], camera="cam_left_wrist"),
        dict(kind="record", record_id="stage_s3_idx3"),
        dict(kind="instructions", section="current_phase"),
        dict(kind="history_index", arm="left"),
    ],
)
def test_field_and_history_recovery_keep_main_view_and_public_proof(pending, query):
    p = pending
    public_request(p, query)
    before = protected_bytes(p)
    metadata = waiting_for_evidence(p)
    assert metadata["evidence_recovery"]["kind"] in (
        "field_lookup",
        "history_lookup",
        "evidence_lookup",
    )
    result = d.recover_evidence(p.root, p.worker, p.first)
    assert result["same_view"] and result["physical_dispatch"] is False
    assert (
        'load("worker_helper")' in result["followup_task"]
        and "--recovery-token" not in result["followup_task"]
    )
    after = d.read(p.folder / "prepared.json")
    assert (
        after["view_sha256"] == p.prepared["view_sha256"]
        and after["prepared_at"] == p.prepared["prepared_at"]
    )
    assert after["lifecycle_after"] > p.final_at and not d.worker_finished(
        p.root, p.event, p.worker
    )
    assert not (p.folder / "recovery.json").exists()
    assert d.read(p.folder / "lookup_recovery.json")["query"] == query
    assert protected_bytes(p) == before
    no_dispatch(p)


def test_unclassifiable_missing_evidence_blocks_and_retains_ticket(pending):
    p = pending
    public_request(p, dict(kind="unknown", path="/private/not-allowed"))
    before = protected_bytes(p)
    result = d.run_pump(p.root, p.worker, p.first)
    metadata = d.read(result["record_path"])
    assert (
        metadata["evidence_blocked"]
        and metadata["scene_retained"]
        and not metadata["new_model_calls_allowed"]
    )
    assert d.read(p.root / "status.json")["phase"] == "evidence_blocked"
    assert not (p.root / "delegation_failure.json").exists()
    assert protected_bytes(p) == before
    no_dispatch(p)
    # The coordinator may finalize without converting the explicit block into
    # a fabricated native task outcome or losing the pending scene.
    atomic(
        p.root / "controller_token_usage.json",
        dict(actor_finished_at=stamp(), usage={}),
    )
    channel = d.DelegatedChannel(p.root, SimpleNamespace())
    channel._cancel()
    atomic(
        p.root / "cancel_requested.json", dict(reason="Operator cancels retained scene")
    )
    with pytest.raises(KeyboardInterrupt):
        channel._cancel()


def test_second_readonly_request_finishes_the_review_instead_of_blocking_or_refreshing(
    pending, monkeypatch
):
    p = pending
    source = public_request(p, dict(kind="fields", fields=["press_motion_constraints"]))
    waiting_for_evidence(p)
    d.recover_evidence(p.root, p.worker, p.first)
    # A second completed public needs_evidence after the small lookup.
    final_time = stamp(1)
    atomic(
        p.root / "delegation/agents/worker-thread/controller_token_usage.json",
        dict(actor_finished_at=final_time),
    )
    source.write_text(source.read_text().replace(p.final_at, final_time))
    from event_trigger.launcher import bounded_delivery

    monkeypatch.setattr(
        bounded_delivery, "verify", lambda *a, **kw: dict(complete=True)
    )
    result = d.run_pump(p.root, p.worker, p.first)
    metadata = d.read(result["record_path"])
    assert metadata["needs_evidence_recovery"]
    assert metadata["evidence_recovery"]["kind"] == "review_continuation"
    assert not (p.root / "delegation/evidence_blocked.json").exists()
    assert not (p.folder / "recovery.json").exists()
    assert not (p.root / "delegation_failure.json").exists()
    no_dispatch(p)


def test_visual_uncertainty_after_lookup_resumes_same_worker_without_rewriting_judgment(
    pending, monkeypatch
):
    p = pending
    source = public_request(p, dict(kind="history", steps=[3], camera="cam_left_wrist"))
    waiting_for_evidence(p)
    d.recover_evidence(p.root, p.worker, p.first)
    final_time = stamp(1)
    source.write_text(
        json.dumps(
            dict(
                timestamp=final_time,
                type="response_item",
                payload=dict(
                    type="message",
                    role="assistant",
                    phase="final_answer",
                    content=[
                        dict(
                            type="output_text",
                            text=json.dumps(
                                dict(
                                    status="needs_evidence",
                                    event_id=p.first,
                                    reason="Images arrived, but the physical effect remains visually uncertain",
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
        p.root / "delegation/agents/worker-thread/controller_token_usage.json",
        dict(actor_finished_at=final_time),
    )
    from event_trigger.launcher import bounded_delivery

    calls = []
    monkeypatch.setattr(
        bounded_delivery,
        "verify",
        lambda *a, **kw: calls.append((a, kw)) or dict(complete=True),
    )
    before = protected_bytes(p)
    metadata = waiting_for_evidence(p)
    assert metadata["evidence_recovery"]["kind"] == "review_continuation"
    resumed = d.recover_evidence(p.root, p.worker, p.first)
    assert resumed["same_view"] and not resumed["physical_dispatch"]
    assert resumed["recovery_kind"] == "review_continuation"
    assert (
        d.read(p.folder / "prepared.json")["view_sha256"] == p.prepared["view_sha256"]
    )
    assert (
        d.read(p.folder / "prepared.json")["prepared_at"] == p.prepared["prepared_at"]
    )
    assert not d.read(p.folder / "review_continuation.json")[
        "control_assessment_supplied"
    ]
    assert protected_bytes(p) == before and calls
    assert not (p.root / "delegation/evidence_blocked.json").exists()
    assert not (p.root / "result.json").exists()
    no_dispatch(p)
    # The worker still chooses the original schema decision. The lifecycle
    # correction never supplies an action, outcome or assessment for it.
    monkeypatch.setenv("CODEX_THREAD_ID", "worker-thread")
    judgment = dict(mode="approve", steps=4)
    receipt = d.decide(p.root, p.worker, p.first, judgment, p.prepared["view_sha256"])
    staged = d.read(receipt["decision_path"])
    assert staged["decision"] == judgment
    assert not Path(p.event["decision_path"]).exists()


def test_visual_uncertainty_cannot_resume_without_actual_complete_delivery(
    pending, monkeypatch
):
    p = pending
    public_request(p, None)
    from event_trigger.launcher import bounded_delivery

    def absent(*a, **kw):
        raise bounded_delivery.DeliveryIncomplete("Actual current image not delivered")

    monkeypatch.setattr(bounded_delivery, "verify", absent)
    result = d.run_pump(p.root, p.worker, p.first)
    assert d.read(result["record_path"])["evidence_blocked"]
    assert not (p.folder / "review_continuation.json").exists()
    no_dispatch(p)


def test_admission_stop_has_distinct_host_exception_and_preserves_primary_contract_error(
    tmp_path,
):
    atomic(
        tmp_path / "delegation/budget_admission_stop.json",
        dict(limit=100, total_tokens=80, allowed=False),
    )
    channel = d.DelegatedChannel(tmp_path, SimpleNamespace())
    with pytest.raises(budget.BudgetAdmissionBlocked):
        channel._cancel()
    atomic(
        tmp_path / "delegation_failure.json", dict(error="Real exact-ticket corruption")
    )
    with pytest.raises(RuntimeError, match="Real exact-ticket corruption"):
        channel._cancel()


def test_review_auditor_accepts_only_proven_same_worker_over_limit_correction(
    correction,
):
    p = correction
    spec = importlib.util.spec_from_file_location(
        "verify_delegation", PROJECT_ROOT / "tools/verify_delegation.py"
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    a = d.assign(p.root, p.event)
    atomic(
        p.root / "delegation/events" / p.event["event_id"] / "view.json",
        dict(input=p.packet),
    )
    rows = [
        dict(
            event_id=p.prior["event_id"],
            worker_id=p.worker,
            worker_thread_id="original-worker",
        ),
        dict(
            event_id=p.event["event_id"],
            worker_id=p.worker,
            worker_thread_id="original-worker",
        ),
    ]
    assert audit.review_limit_errors(p.root, rows, 1) == []
    record = d.read(p.controller)
    record["physical_actions"] = 1
    atomic(p.controller, record)
    assert audit.review_limit_errors(p.root, rows, 1)


def test_retired_compacted_context_reroutes_only_proved_zero_action_ticket(pending):
    p = pending
    waiting_for_evidence(p)
    atomic(
        p.native / "retired.json",
        dict(
            event_id=p.event["event_id"],
            index=p.event["index"],
            context_generation=1,
            physical_actions=0,
            decision_received=False,
            disposition="not_executed",
        ),
    )
    before = {
        str(path): path.read_bytes()
        for path in [
            p.native / "input.json",
            p.native / "schema.json",
            p.root / "episode/agent/NOTES.md",
            p.root / "ACK.json",
            p.root / "queue.json",
        ]
    }
    result = d.recover_evidence(p.root, p.worker, p.first)
    assert (
        result["review_retired"]
        and result["collect_next"]
        and result["physical_dispatch"] is False
    )
    assert d.read(p.directory / "pump_cursor.json")["phase"] == "awaiting_staged"
    assert {str(path): path.read_bytes() for path in map(Path, before)} == before
    no_dispatch(p)


@pytest.mark.parametrize(
    "bad", ["actions", "decision_received", "generation", "worker"]
)
def test_retired_context_never_reroutes_unknown_action_or_wrong_identity(pending, bad):
    p = pending
    waiting_for_evidence(p)
    proof = dict(
        event_id=p.event["event_id"],
        index=p.event["index"],
        context_generation=1,
        physical_actions=0,
        decision_received=False,
        disposition="not_executed",
    )
    if bad == "actions":
        proof["physical_actions"] = 1
    if bad == "decision_received":
        proof["decision_received"] = True
    if bad == "generation":
        proof["context_generation"] = 0
    if bad == "worker":
        active = d.read(p.root / "delegation/active_worker.json")
        active["worker_id"] = "worker-9999"
        atomic(p.root / "delegation/active_worker.json", active)
    atomic(p.native / "retired.json", proof)
    with pytest.raises(ValueError):
        d.recover_evidence(p.root, p.worker, p.first)
    assert (p.directory / "pump_process.json").exists()
    assert not (p.folder / "recovery.json").exists()
    no_dispatch(p)


def test_budget_block_unblocks_worker_awaiting_accepted_ticket(tmp_path, monkeypatch):
    directory = d.worker_directory(tmp_path, "worker-0000")
    directory.mkdir(parents=True)
    atomic(directory / "pump_cursor.json", dict(event_id="local-0000"))
    receipt = dict(allowed=False, observed_total_tokens=11500000, limit=12000000)

    def stopped(*args):
        raise budget.BudgetAdmissionBlocked(receipt)

    monkeypatch.setattr(d, "pump", stopped)
    result = d.run_pump(tmp_path, "worker-0000", "local-0000")
    assert d.read(result["record_path"])["budget_blocked"]
    signal = d.read(tmp_path / "delegation/events/local-0000/next.json")
    assert signal["window_done"] and signal["budget_blocked"]
    assert not (tmp_path / "delegation_failure.json").exists()
