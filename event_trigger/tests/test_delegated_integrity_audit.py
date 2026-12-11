"""The exact finished worker judgment, not just its evidence, is immutable."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from event_trigger.launcher import bounded_delivery, delegation as d
from event_trigger.launcher.local_channel import atomic
from event_trigger.paths import PROJECT_ROOT


@pytest.fixture
def committed(tmp_path, monkeypatch):
    root = tmp_path / "run"
    native = root / "events/local-0000"
    folder = root / "delegation/events/local-0000"
    atomic(root / "config.json", dict(agent=dict(decision_mode="delegated_v2")))
    atomic(root / "actor_binding.json", dict(thread_id="coordinator-thread"))
    atomic(native / "input.json", dict(request_id="request", step_id=9))
    schema = dict(
        type="object",
        required=["decision"],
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
        additionalProperties=False,
    )
    atomic(native / "schema.json", schema)
    event = dict(
        event_id="local-0000",
        index=0,
        step_id=9,
        request_id="request",
        input_path=str(native / "input.json"),
        schema_path=str(native / "schema.json"),
        input_sha256=d.sha(native / "input.json"),
        decision_path=str(native / "decision.json"),
        delivered_path=str(native / "delivered.json"),
    )
    atomic(native / "event.json", event)
    atomic(root / "current_event.json", event)
    atomic(
        folder / "assignment.json",
        dict(
            event_id=event["event_id"],
            input_sha256=event["input_sha256"],
            worker_id="worker-0000",
            coordinator_thread_id="coordinator-thread",
        ),
    )
    atomic(folder / "view.json", dict(input=dict(step_id=9), exact="public evidence"))
    atomic(
        folder / "prepared.json",
        dict(
            event_id=event["event_id"],
            input_sha256=event["input_sha256"],
            worker_id="worker-0000",
            thread_id="worker-thread",
            view_sha256=d.sha(folder / "view.json"),
            native_compactions=0,
            images=[],
            instruction_after=[],
            transport_protocol="bounded_view_v1",
        ),
    )
    atomic(
        root / "delegation/active_worker.json", dict(worker_id="worker-0000", reviews=0)
    )
    atomic(
        root / "delegation/agents/worker-thread/controller_token_usage.json",
        dict(context_compaction_generation=0),
    )
    monkeypatch.setattr(d.DelegatedUsage, "refresh", lambda self: {})
    proof = dict(protocol="bounded_view_v1", pages=[dict(part=1)], supplements=[])
    monkeypatch.setattr(bounded_delivery, "verify", lambda *args: deepcopy(proof))
    monkeypatch.setenv("CODEX_THREAD_ID", "worker-thread")
    prepared = d.read(folder / "prepared.json")
    d._decide(
        root,
        "worker-0000",
        event["event_id"],
        dict(mode="approve", steps=4),
        prepared["view_sha256"],
    )
    monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-thread")
    return root, native, folder, event


def test_actual_completed_decision_relay_is_idempotent(committed):
    root, native, folder, event = committed
    d.relay(root, event)
    first = (native / "decision.json").stat().st_mtime_ns
    d.relay(root, event)
    assert (native / "decision.json").stat().st_mtime_ns == first
    assert d.read(native / "decision.json")["decision"] == dict(mode="approve", steps=4)
    assert d.read(root / "delegation/active_worker.json")["reviews"] == 1


def test_shape_error_is_published_for_native_correction_not_transport_failure(
    committed, monkeypatch
):
    root, native, folder, event = committed
    (folder / "staged.json").unlink()
    (folder / "decision_attempt.json").unlink()
    monkeypatch.setenv("CODEX_THREAD_ID", "worker-thread")
    decision = dict(mode="approve", steps=0)
    d.decide(
        root,
        "worker-0000",
        event["event_id"],
        decision,
        d.read(folder / "prepared.json")["view_sha256"],
    )
    assert not (root / "delegation_failure.json").exists()
    monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-thread")
    d.relay(root, event)
    assert d.read(native / "decision.json") == dict(decision=decision)
    # This is transport-only. The real frozen-host test proves zero-motion
    # rejection, same-worker correction and second-error exhaustion.


def test_compacted_unsubmitted_worker_requests_evidence_refresh_with_no_action_attempt(
    committed, monkeypatch
):
    root, native, folder, event = committed
    (folder / "staged.json").unlink()
    (folder / "decision_attempt.json").unlink()
    atomic(
        root / "delegation/agents/worker-thread/controller_token_usage.json",
        dict(context_compaction_generation=1),
    )
    monkeypatch.setenv("CODEX_THREAD_ID", "worker-thread")
    response = d.decide(
        root,
        "worker-0000",
        event["event_id"],
        dict(mode="approve", steps=4),
        d.read(folder / "prepared.json")["view_sha256"],
    )
    assert response["needs_evidence_recovery"] and not response["physical_dispatch"]
    assert (folder / "delivery_incomplete.json").exists()
    assert not (folder / "decision_attempt.json").exists()
    assert (
        not (folder / "staged.json").exists()
        and not (native / "decision.json").exists()
    )
    assert not (root / "delegation_failure.json").exists()


@pytest.mark.parametrize(
    "damage",
    [
        "legal_decision_edit",
        "missing_attempt",
        "attempt_event",
        "attempt_view",
        "attempt_thread",
        "attempt_hash",
        "assignment_event",
        "assignment_input",
        "assignment_owner",
        "prepared_event",
        "prepared_input",
        "prepared_worker",
    ],
)
def test_changed_judgment_or_host_binding_never_reaches_native(committed, damage):
    root, native, folder, event = committed
    if damage == "legal_decision_edit":
        path = folder / "staged.json"
        value = d.read(path)
        value["decision"]["steps"] = (
            3  # Still schema-valid; it is a different approval.
        )
    elif damage == "missing_attempt":
        (folder / "decision_attempt.json").unlink()
        path = None
    else:
        record, field = damage.split("_", 1)
        path = folder / (
            ("decision_attempt" if record == "attempt" else record) + ".json"
        )
        value = d.read(path)
        key = dict(
            event="event_id",
            view="view_sha256",
            thread="worker_thread_id",
            hash="decision_sha256",
            input="input_sha256",
            owner="coordinator_thread_id",
            worker="worker_id",
        )[field]
        value[key] = "another-binding"
    if path:
        atomic(path, value)
    with pytest.raises(ValueError):
        d.relay(root, event)
    assert not (native / "decision.json").exists()
    assert not (native / "delivered.json").exists()
    assert not (folder / "relay_intent.json").exists()


def test_readonly_model_replay_copies_public_images_and_rejects_future_evidence(
    tmp_path, monkeypatch
):
    from PIL import Image

    spec = importlib.util.spec_from_file_location(
        "readonly_replay", PROJECT_ROOT / "tools/replay_delegated_input.py"
    )
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    source = tmp_path / "recorded"
    native = source / "events/local-0000"
    packet = dict(
        episode_id="public-episode",
        request_id="same-request",
        step_id=9,
        owner="system0",
        press_review=dict(states=dict(left="loading")),
        system05=dict(instance_id="same-stage"),
        skill_route=dict(skill="robot-grasp-mix"),
        system0_proposal=dict(
            proposal_id="exact",
            candidate_motion_columns=["action"],
            candidate_motion_units={"action": "index"},
        ),
    )
    atomic(native / "input.json", packet)
    atomic(
        native / "schema.json",
        dict(
            type="object",
            properties=dict(decision=dict(type="object")),
            required=["decision"],
        ),
    )
    event = dict(
        event_id="local-0000",
        index=0,
        step_id=9,
        input_path=str(native / "input.json"),
        input_sha256=d.sha(native / "input.json"),
    )
    atomic(native / "event.json", event)
    images = []
    for n, camera in enumerate(("cam_high", "cam_left_wrist", "cam_right_wrist")):
        path = source / "rgb" / (camera + ".png")
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (8, 6), (n * 40, 20, 10)).save(path)
        images.append(dict(path=str(path), camera=camera, role="current_rgb"))
    atomic(
        source / "delegation/events/local-0000/view.json",
        dict(
            event=event,
            input=packet,
            standing_context=dict(input_guide="Current full public rules"),
            decision_contract={},
            view_images=images,
        ),
    )
    before = {
        str(p): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in source.rglob("*")
        if p.is_file()
    }
    output = tmp_path / "fresh-worker"
    report = replay.prepare(source, "local-0000", output)
    assert report["image_count"] == 3 and not report["native_control_channel_available"]
    monkeypatch.setenv("CODEX_THREAD_ID", "fresh-readonly-worker")
    assert replay.bound(output) == output
    evidence = replay.query(
        output,
        dict(
            kind="fields",
            fields=["press_motion_constraints", "candidate_motion_columns"],
        ),
    )
    assert (
        evidence["data"]["fields"]["press_motion_constraints"]["status"]
        == "not_applicable"
    )
    assert evidence["data"]["fields"]["candidate_motion_columns"]["value"] == ["action"]
    future = replay.query(output, dict(kind="history", steps=[10], camera="cam_high"))
    assert future["evidence"]["error"]["code"] == "future_ack"
    assert {
        str(p): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in source.rglob("*")
        if p.is_file()
    } == before
    copied = json.loads((output / "snapshot.json").read_text())["view_images"]
    assert all(Path(item["path"]).is_relative_to(output) for item in copied)
    assert not list(output.glob("**/decision.json")) and not list(
        output.glob("**/staged.json")
    )
