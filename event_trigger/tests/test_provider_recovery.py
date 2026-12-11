from datetime import datetime, timezone
import json

from event_trigger.launcher import provider_recovery as recovery
from event_trigger.launcher.local_channel import atomic
from test_evidence_api import pending, snapshot
from test_evidence_transport import transport


def setup(p, monkeypatch):
    monkeypatch.setattr(recovery, "process_alive", lambda record: True)
    p.event["delivered_path"] = str(p.native / "delivered.json")
    atomic(p.root / "current_event.json", p.event)
    atomic(
        p.root / "delegation/router/process.json",
        {"pid": 12345, "owner": "coordinator"},
    )
    atomic(
        p.root / "delegation/coordinator_lifecycle.json",
        dict(worker_id=p.worker, worker_agent="/coordinator/" + p.worker),
    )
    source = p.root / "frozen"
    source.mkdir()
    atomic(p.root / "launch_manifest.json", dict(framework_source=str(source)))
    row = dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        type="event_msg",
        payload=dict(
            type="task_complete",
            turn_id="failed-turn",
            error=dict(
                message="Selected model is at capacity",
                codex_error_info="server_overloaded",
            ),
        ),
    )
    with p.log.open("a") as stream:
        stream.write(json.dumps(row) + "\n")


def test_actual_provider_failure_returns_same_worker_readonly_bootstrap(
    transport, monkeypatch
):
    p = transport
    setup(p, monkeypatch)
    before = snapshot(p.root)
    result = recovery.plan(p.root)
    assert result["recoverable"] and result["agent"] == "/coordinator/" + p.worker
    assert (
        result["event_id"] == p.event["event_id"]
        and result["step_id"] == p.event["step_id"]
    )
    assert result["physical_dispatch"] is False and result["new_scene"] is False
    assert "--action worker-helper" in result["bootstrap"]
    assert p.event["event_id"] in result["bootstrap"]
    assert 'store("bounded_worker_view",null)' in result["bootstrap"]
    assert snapshot(p.root) == before


def test_no_retry_after_router_exit_or_current_submission(transport, monkeypatch):
    p = transport
    setup(p, monkeypatch)
    monkeypatch.setattr(recovery, "process_alive", lambda record: False)
    assert not recovery.plan(p.root)["recoverable"]
    monkeypatch.setattr(recovery, "process_alive", lambda record: True)
    atomic(p.folder / "staged.json", {"decision": "already submitted"})
    assert not recovery.plan(p.root)["recoverable"]


def test_no_duplicate_retry_once_same_worker_has_started_again(transport, monkeypatch):
    p = transport
    setup(p, monkeypatch)
    with p.log.open("a") as stream:
        stream.write(
            json.dumps(dict(type="event_msg", payload=dict(type="task_started"))) + "\n"
        )
    assert not recovery.plan(p.root)["recoverable"]


def test_explicit_scene_hold_never_becomes_a_provider_retry(transport, monkeypatch):
    p = transport
    setup(p, monkeypatch)
    atomic(
        p.root / "delegation/evidence_blocked.json", {"new_model_calls_allowed": False}
    )
    assert not recovery.plan(p.root)["recoverable"]
