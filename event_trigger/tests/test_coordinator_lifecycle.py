"""Same episode/owner survives coordinator suspension; no motion is authorized."""

import json
from types import SimpleNamespace as S
import pytest
from event_trigger.launcher import coordinator_lifecycle as life, delegation
from event_trigger.launcher.local_channel import atomic, LocalChannel
from event_trigger.launcher.session_usage import SessionUsage


@pytest.fixture
def parked(tmp_path, monkeypatch):
    root = tmp_path / "episode"
    root.mkdir()
    atomic(
        root / "config.json",
        dict(agent=dict(delegation=dict(coordinator_lifecycle="event_parked"))),
    )
    log = root / "public.jsonl"
    log.write_text("")
    binding = dict(thread_id="actual-coordinator", session_path=str(log))
    atomic(root / "actor_binding.json", binding)
    atomic(
        root / "delegation/events/local-0000/assignment.json",
        dict(worker_id="worker-0000", coordinator_thread_id="actual-coordinator"),
    )
    atomic(root / "delegation/active_worker.json", dict(worker_id="worker-0000"))
    atomic(
        root / "delegation/workers/worker-0000/pump_process.json",
        dict(event_id="local-0000"),
    )
    monkeypatch.setenv("CODEX_THREAD_ID", "actual-coordinator")
    monkeypatch.setattr(life, "now", lambda: "2026-10-25T10:00:00Z")
    agent = "/root/coordinator/worker_0000"
    call = dict(
        type="response_item",
        payload=dict(
            type="function_call",
            call_id="spawn-real",
            name="spawn_agent",
            arguments=json.dumps(
                dict(
                    task_name="worker_0000",
                    message=delegation.worker_prompt(root, "worker-0000", "local-0000"),
                    fork_turns="none",
                    model="gpt-6.1-sol",
                    reasoning_effort="xhigh",
                )
            ),
        ),
    )
    output = dict(
        type="response_item",
        payload=dict(
            type="function_call_output",
            call_id="spawn-real",
            output=json.dumps(dict(task_name=agent)),
        ),
    )
    log.write_text(json.dumps(call) + "\n" + json.dumps(output) + "\n")
    return S(root=root, log=log, binding=binding, agent=agent)


def final(p, value, at="2026-10-25T10:00:01Z"):
    row = dict(
        timestamp=at,
        type="response_item",
        payload=dict(
            type="message",
            role="assistant",
            phase="final",
            content=[dict(type="output_text", text=json.dumps(value))],
        ),
    )
    with p.log.open("a") as out:
        out.write(json.dumps(row) + "\n")
    return at


def test_only_proved_parked_final_keeps_original_unexecuted_ticket_alive(parked):
    p = parked
    receipt = life.park(p.root, "worker-0000", "local-0000", p.agent)
    at = final(p, dict(status="coordinator_parked", park_token=receipt["park_token"]))
    assert life.effective_finished(p.root, p.binding, at) is None
    assert (
        life.effective_finished(p.root, p.binding, at) is None
    )  # Exact same receipt is idempotent.
    atomic(
        p.root / "controller_token_usage.json", dict(usage={}, actor_finished_at=None)
    )
    LocalChannel(p.root, S())._cancel()
    assert not list(p.root.glob("**/decision.json"))
    assert life.callback(p.root, "worker-0000", "local-0012") == dict(
        worker_id="worker-0000",
        first_event_id="local-0000",
        target="/root/coordinator",
        meaning="Routing notification only; no control judgment or task outcome",
    )


@pytest.mark.parametrize("bad", ["wrong_nonce", "error_final", "later_final"])
def test_unexpected_coordinator_exit_is_not_masked_by_an_old_parking_receipt(
    parked, bad
):
    p = parked
    receipt = life.park(p.root, "worker-0000", "local-0000", p.agent)
    value = dict(status="coordinator_parked", park_token=receipt["park_token"])
    if bad == "wrong_nonce":
        value["park_token"] = "fake"
    if bad == "error_final":
        value = dict(status="error")
    at = final(p, value)
    if bad == "later_final":
        assert life.effective_finished(p.root, p.binding, at) is None
        at = final(p, value, at="2026-10-25T10:00:02Z")
    assert life.effective_finished(p.root, p.binding, at) == at
    atomic(p.root / "controller_token_usage.json", dict(usage={}, actor_finished_at=at))
    with pytest.raises(RuntimeError, match="Controller ended"):
        LocalChannel(p.root, S())._cancel()


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_owner",
        "wrong_worker",
        "missing_spawn",
        "wrong_task_name",
        "wrong_model",
        "wrong_effort",
    ],
)
def test_parking_requires_actual_owner_exact_window_and_successful_public_spawn(
    parked, monkeypatch, mutation
):
    p = parked
    if mutation == "wrong_owner":
        monkeypatch.setenv("CODEX_THREAD_ID", "other-controller")
    if mutation == "wrong_worker":
        atomic(
            p.root / "delegation/events/local-0000/assignment.json",
            dict(worker_id="worker-9999", coordinator_thread_id="actual-coordinator"),
        )
    if mutation == "missing_spawn":
        p.log.write_text("")
    if mutation == "wrong_task_name":
        p.log.write_text(p.log.read_text().replace("worker_0000", "worker_9999"))
    if mutation == "wrong_model":
        p.log.write_text(p.log.read_text().replace("gpt-6.1-sol", "wrong-model"))
    if mutation == "wrong_effort":
        p.log.write_text(p.log.read_text().replace("xhigh", "high"))
    with pytest.raises(ValueError):
        life.park(p.root, "worker-0000", "local-0000", p.agent)
    assert not life.state_path(p.root).exists()
    assert not list(p.root.glob("**/decision.json"))


def test_encrypted_spawn_message_still_has_a_verifiable_public_creation_receipt(parked):
    p = parked
    lines = p.log.read_text().splitlines()
    call = json.loads(lines[0])
    args = json.loads(call["payload"]["arguments"])
    args["message"] = "gAAAA-public-transport-encrypted-body"
    call["payload"]["arguments"] = json.dumps(args)
    p.log.write_text(json.dumps(call) + "\n" + lines[1] + "\n")
    assert life.park(p.root, "worker-0000", "local-0000", p.agent)["coordinator_parked"]


def test_resume_retains_same_conversation_and_close_waits_for_its_new_real_final(
    parked, monkeypatch
):
    p = parked
    receipt = life.park(p.root, "worker-0000", "local-0000", p.agent)
    at = final(p, dict(status="coordinator_parked", park_token=receipt["park_token"]))
    assert life.effective_finished(p.root, p.binding, at) is None
    monkeypatch.setattr(life, "now", lambda: "2026-10-25T10:00:03Z")
    assert life.resume(p.root) == dict(worker_id="worker-0000", event_id="local-0000")
    assert life.effective_finished(p.root, p.binding, at) is None
    with pytest.raises(ValueError, match="unresolved"):
        life.close(p.root)
    atomic(p.root / "result.json", dict(native_success=False, native_actions=3500))
    life.close(p.root)
    assert life.effective_finished(p.root, p.binding, at) is None
    end = final(p, dict(status="finished"), at="2026-10-25T10:00:04Z")
    assert life.effective_finished(p.root, p.binding, end) == end
    assert life.resume(p.root) == dict(closed=True)


def test_legacy_coordinator_lifecycle_is_unchanged(tmp_path):
    assert not life.enabled(tmp_path)
    assert life.effective_finished(tmp_path, {}, "actual-final") == "actual-final"
    assert life.callback(tmp_path, "worker-0000", "local-0000") is None


def test_resumed_turn_clears_stale_final_without_dropping_or_duplicating_provider_tokens(
    tmp_path,
):
    log = tmp_path / "session.jsonl"
    atomic(
        tmp_path / "actor_binding.json", dict(thread_id="same", session_path=str(log))
    )
    usage = dict(
        input_tokens=90, output_tokens=10, total_tokens=100, cached_input_tokens=20
    )
    rows = [
        dict(
            timestamp="2026-10-25T10:00:00Z",
            type="response_item",
            payload=dict(type="message", role="assistant", phase="final", content=[]),
        ),
        dict(
            timestamp="2026-10-25T10:00:01Z",
            type="token_usage_record",
            payload=dict(
                thread_id="same",
                response_id="first",
                thread_token_usage=usage,
                usage=usage,
            ),
        ),
    ]
    log.write_text("".join(json.dumps(x) + "\n" for x in rows))
    collector = SessionUsage(tmp_path)
    collector.refresh()
    first = json.loads((tmp_path / "controller_token_usage.json").read_text())
    assert first["actor_finished_at"]
    with log.open("a") as out:
        out.write(
            json.dumps(
                dict(timestamp="2026-10-25T10:00:02Z", type="turn_context", payload={})
            )
            + "\n"
        )
    collector.refresh()
    again = json.loads((tmp_path / "controller_token_usage.json").read_text())
    assert again["actor_finished_at"] is None and again["usage"]["total_tokens"] == 100
    assert len((tmp_path / "provider_token_events.jsonl").read_text().splitlines()) == 1


def test_accounting_park_receipt_cannot_overwrite_concurrent_resume(
    parked, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    p = parked
    receipt = life.park(p.root, "worker-0000", "local-0000", p.agent)
    at = final(p, dict(status="coordinator_parked", park_token=receipt["park_token"]))
    entered, released = Event(), Event()
    real = life._public_final

    def pending(*args):
        entered.set()
        assert released.wait(5)
        return real(*args)

    monkeypatch.setattr(life, "_public_final", pending)
    monkeypatch.setattr(life, "now", lambda: "2026-10-25T10:00:03Z")
    with ThreadPoolExecutor(max_workers=2) as pool:
        billing = pool.submit(life.effective_finished, p.root, p.binding, at)
        assert entered.wait(5)
        routing = pool.submit(life.resume, p.root)
        released.set()
        assert billing.result(timeout=5) is None
        assert routing.result(timeout=5) == dict(
            worker_id="worker-0000", event_id="local-0000"
        )
    assert life.read(life.state_path(p.root))["phase"] == "active"
    assert life.effective_finished(p.root, p.binding, at) is None


def test_parked_worker_notifies_parent_for_real_recovery_before_releasing_slot(parked):
    prompt = delegation.worker_prompt(parked.root, "worker-0000", "local-0000")
    assert (
        "window_done/finished/needs_evidence/needs_evidence_recovery/budget_blocked/evidence_blocked"
        in prompt
    )
    assert "collaboration.followup_task" in prompt
    assert "do not send judgment text/images" in prompt
    assert (
        "Ordinary within-stage judgments or evidence lookup do not wake the parent"
        in prompt
    )


def test_resume_cli_binds_exact_metadata_receipt_without_advancing_twice(
    parked, monkeypatch, capsys
):
    from pathlib import Path
    from event_trigger.launcher import episode_router as router

    p = parked
    atomic(
        p.root / "launch_manifest.json",
        dict(framework_source=str(Path(delegation.__file__).resolve().parents[3])),
    )
    monkeypatch.setattr(delegation, "coordinator", lambda root: "actual-coordinator")
    monkeypatch.setattr(
        router,
        "launch",
        lambda root: dict(owner="actual-coordinator", pid=1, start_ticks="x"),
    )
    router._publish(
        p.root, dict(worker_id="worker-0000", event_id="local-0000", finished=False)
    )
    argv = [
        "--run",
        str(p.root),
        "--action",
        "coordinator-resume",
        "--metadata-request",
        "d" * 32,
    ]
    delegation._main(argv)
    first = json.loads(capsys.readouterr().out)
    delegation._main(argv)
    assert json.loads(capsys.readouterr().out) == first
    assert first["worker_id"] == "worker-0000"
    assert (
        life.read(p.root / "delegation/router/coordinator_cursor.json")["next_sequence"]
        == 1
    )
    receipt = life.read(
        p.root / "delegation/router/delivery_receipts" / ("d" * 32 + ".json")
    )
    assert receipt["scope"]["request_kind"] == "coordinator-resume"
    assert receipt["scope"]["owner"] == "actual-coordinator"
    assert not list(p.root.glob("**/decision.json"))
