from datetime import datetime, timedelta, timezone
import json

from event_trigger.launcher.evidence_recovery import classify, helper_binding_loss
from event_trigger.launcher.local_channel import atomic
from test_evidence_api import pending
from test_evidence_transport import transport


def error(p, identifier="actual-helper-error", *, seconds=10, helper=True):
    p.event.setdefault("delivered_path", str(p.native / "delivered.json"))
    timestamp = (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()
    code = (
        'await eval(load("worker_helper"))({mode:"approve"});'
        if helper
        else "await anotherFunction();"
    )
    rows = [
        dict(
            timestamp=timestamp,
            type="response_item",
            payload=dict(
                type="custom_tool_call", name="exec", call_id=identifier, input=code
            ),
        ),
        dict(
            timestamp=timestamp,
            type="response_item",
            payload=dict(
                type="custom_tool_call_output",
                call_id=identifier,
                output="Script error: TypeError: eval(...) is not a function",
            ),
        ),
    ]
    with p.log.open("a") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return timestamp


def test_actual_missing_helper_uses_readonly_recovery_without_a_decision(transport):
    p = transport
    error(p)
    before = p.event.copy()
    result = classify(p.root, p.event, p.prepared)
    assert result["kind"] == "helper_restore"
    assert result["proof"]["call_id"] == "actual-helper-error"
    assert result["proof"]["physical_dispatch"] is False
    assert p.event == before and not (p.folder / "staged.json").exists()
    assert not p.root.joinpath("delegation/evidence_blocked.json").exists()


def test_claim_without_actual_helper_error_is_not_a_restore_permission(transport):
    p = transport
    error(p, helper=False)
    assert helper_binding_loss(p.root, p.event, p.prepared) is None


def test_no_restore_after_current_submission(transport):
    p = transport
    error(p)
    atomic(p.folder / "staged.json", {"decision": "already staged"})
    assert helper_binding_loss(p.root, p.event, p.prepared) is None


def test_distinct_later_error_can_restore_but_an_old_error_cannot(transport):
    p = transport
    timestamp = error(p)
    p.prepared["lifecycle_after"] = (
        datetime.fromisoformat(timestamp) + timedelta(seconds=1)
    ).isoformat()
    assert helper_binding_loss(p.root, p.event, p.prepared) is None
    error(p, "later-helper-error", seconds=20)
    assert (
        classify(p.root, p.event, p.prepared)["proof"]["call_id"]
        == "later-helper-error"
    )
