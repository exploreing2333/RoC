"""Bound terminal provenance and exact recipient-scoped evidence reuse."""

import base64
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from PIL import Image
import pytest

from event_trigger.launcher import bounded_delivery as wire, delegation as d, recipient_images
from event_trigger.launcher.local_channel import atomic
from event_trigger.paths import PROJECT_ROOT
from event_trigger.policy_agent.robodojo.skill.instruction_delivery import InstructionDelivery
from test_delegation import fixture, event
from test_evidence_api import pending
from test_evidence_transport import transport, public_receipt


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    root = fixture(tmp_path, monkeypatch)
    atomic(root / "config.json", dict(agent=dict(decision_mode="delegated_v2")))
    images = []
    for n, camera in enumerate(("cam_high", "cam_left_wrist", "cam_right_wrist")):
        path = root / "episode/rollout" / f"{camera}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 10), (n * 50, 20, 30)).save(path)
        images.append(dict(camera=camera, path=str(path), role="current_rgb"))
    monkeypatch.setattr(
        InstructionDelivery, "prepare", lambda self, packet, workspace: deepcopy(packet)
    )
    log = root / "worker-public.jsonl"
    log.write_text("")

    def open_view(n, *, extra=None, epoch=0, delivery_epoch=None):
        monkeypatch.setenv("CODEX_THREAD_ID", "coordinator")
        ev = event(root, n)
        schema = d.read(ev["schema_path"])
        schema["properties"]["decision"] = dict(
            anyOf=[schema["properties"]["decision"]]
        )
        atomic(Path(ev["schema_path"]), schema)
        packet = d.read(ev["input_path"])
        packet.update(step_id=0, images=deepcopy(images), task="episode_alpha")
        packet.update(extra or {})
        atomic(ev["input_path"], packet)
        ev.update(step_id=0, input_sha256=d.sha(ev["input_path"]))
        atomic(root / "events" / ev["event_id"] / "event.json", ev)
        atomic(root / "current_event.json", ev)
        assignment = d.assign(root, ev)
        monkeypatch.setenv("CODEX_THREAD_ID", "worker-thread")
        atomic(
            root / "delegation/agents/worker-thread/controller_token_usage.json",
            dict(context_compaction_generation=epoch),
        )
        atomic(
            root / "delegation/agents/worker-thread/actor_binding.json",
            dict(session_path=str(log)),
        )
        view = d._view(
            root, assignment["worker_id"], ev["event_id"], delivery_epoch=delivery_epoch
        )
        wire.prepare(root, ev["event_id"], view)
        return ev, assignment, view

    def delivered(ev):
        folder = root / "delegation/events" / ev["event_id"]
        prepared = d.read(folder / "prepared.json")
        packet = d.read(folder / "transport.json")["complete_packet"]
        blocks = [dict(type="input_text", text=wire.encoded(packet))]
        blocks += [
            dict(
                type="input_image",
                image_url="data:image/png;base64,"
                + base64.b64encode(Path(item["path"]).read_bytes()).decode(),
            )
            for item in prepared["images"]
        ]
        with log.open("a") as output:
            output.write(
                json.dumps(
                    dict(
                        timestamp=(
                            datetime.now(timezone.utc) + timedelta(seconds=1)
                        ).isoformat(),
                        payload=dict(
                            type="custom_tool_call_output",
                            call_id=ev["event_id"],
                            output=blocks,
                        ),
                    )
                )
                + "\n"
            )
        wire.verify(root, ev["event_id"], prepared)
        atomic(
            Path(ev["delivered_path"]),
            dict(event_id=ev["event_id"], input_sha256=ev["input_sha256"]),
        )
        active = d.read(root / "delegation/active_worker.json")
        active.update(
            reviews=active["reviews"] + 1,
            causal_anchor_sent=True,
            instruction_sent=prepared["instruction_after"],
            memory_through=0,
        )
        atomic(root / "delegation/active_worker.json", active)
        return packet

    return root, images, open_view, delivered


@pytest.mark.parametrize(
    "terminal",
    [dict(task_completion_review={}), dict(allowed_decisions=["verify_completion"])],
)
def test_terminal_worker_actually_receives_bound_past_unverified_provenance(
    viewer, terminal
):
    root, _, open_view, _ = viewer
    record = dict(
        at_step=0,
        advance=True,
        next_text="Next occurrence",
        completed_subtasks=["Old occurrence"],
        evidence=dict(
            instance_id="past",
            completion_basis="policy_trusted",
            effect_status="unverified",
        ),
    )
    future = deepcopy(record)
    future.update(at_step=1)
    future["evidence"]["instance_id"] = "future"
    atomic(root / "episode/rollout/stage_commits.json", [record, future])
    ev, _, view = open_view(0, extra=terminal)
    actual = view["input"]["accepted_stage_outcomes"]
    assert (
        actual["accepted_occurrences"] == 1
        and actual["actor_verified_occurrences"] == 0
    )
    assert actual["unverified_occurrences"] == [
        dict(stage_instance="past", at_ack=0, record_id="stage_past")
    ]
    assert (
        view["current_review"]["completion_evidence_field"]
        == "input.accepted_stage_outcomes"
    )
    assert "accepted_stage_outcomes" not in d.read(
        ev["input_path"]
    )  # Native immutable ticket is unchanged.
    saved = d.read(root / "delegation/events" / ev["event_id"] / "transport.json")[
        "complete_packet"
    ]
    assert saved["input"]["accepted_stage_outcomes"] == actual
    assert not list(root.glob("**/decision.json"))


def test_main_pixels_reuse_only_after_proved_delivery_and_keep_current_descriptors(
    viewer,
):
    root, images, open_view, delivered = viewer
    ev, _, first = open_view(0)
    assert len(first["view_images"]) == 3
    assert not recipient_images.receipts(root, "worker-0000", 0, 0, "one")
    prepared = d.read(root / "delegation/events" / ev["event_id"] / "prepared.json")
    with pytest.raises(wire.DeliveryIncomplete):
        wire.verify(root, ev["event_id"], prepared)
    assert not recipient_images.receipts(root, "worker-0000", 0, 0, "one")
    delivered(ev)
    _, _, second = open_view(1)
    assert second["view_images"] == [] and len(second["reused_images"]) == 3
    assert second["input"]["images"] == images
    assert all(
        item["prior_delivery"]["event_id"] == ev["event_id"]
        for item in second["reused_images"]
    )
    assert "review_guidance" in first and "review_guidance" not in second
    assert "press_success_rule" not in second["current_review"]


@pytest.mark.parametrize(
    "change", ["new_pixels", "new_context", "new_worker", "explicit_refresh"]
)
def test_new_pixels_recipient_context_and_explicit_refresh_still_deliver(
    viewer, change
):
    _, images, open_view, delivered = viewer
    ev, _, _ = open_view(0)
    delivered(ev)
    extra = {}
    epoch = 0
    refresh = None
    if change == "new_pixels":
        Image.new("RGB", (12, 10), (255, 0, 0)).save(images[0]["path"])
    elif change == "new_context":
        epoch = 1
    elif change == "new_worker":
        extra["system05"] = dict(
            instance_id="s1_idx1",
            committed_idx=1,
            current_subtask="Synthetic goal",
            approved_completed_subtasks=["Synthetic goal"],
        )
    else:
        refresh = "actual-read-only-recovery"
    _, assignment, second = open_view(
        1, extra=extra, epoch=epoch, delivery_epoch=refresh
    )
    assert len(second["view_images"]) == (1 if change == "new_pixels" else 3)
    if change == "new_worker":
        assert (
            assignment["worker_id"] == "worker-0001" and not assignment["reuse_worker"]
        )


def test_a_reused_main_image_cannot_survive_a_changed_prior_proof(viewer):
    root, _, open_view, delivered = viewer
    ev, _, _ = open_view(0)
    delivered(ev)
    later, _, _ = open_view(1)
    cache = (
        recipient_images.directory(root, "worker-0000", 0, 0)
        / "context/image_receipts.json"
    )
    value = d.read(cache)
    value["references"] = {}
    atomic(cache, value)
    with pytest.raises(ValueError, match="proved recipient/context"):
        delivered(later)
    assert not list(root.glob("**/decision.json"))


def test_main_full_frames_seed_history_reuse_but_a_new_crop_is_delivered(transport):
    p = transport
    # This is a real prepared main transport containing a historical full image,
    # as supplied by automatic causal landmarks in production.
    image = p.rows[1]["after_images"][1]
    p.view["view_images"].append(dict(image, role="wrist_low"))
    atomic(p.folder / "view.json", p.view)
    p.prepared.update(
        view_sha256=d.sha(p.folder / "view.json"),
        images=[
            dict(path=item["path"], camera=item["camera"], sha256=d.sha(item["path"]))
            for item in p.view["view_images"]
        ],
    )
    atomic(p.folder / "prepared.json", p.prepared)
    wire.prepare(p.root, p.event["event_id"], p.view)
    complete = d.read(p.folder / "transport.json")["complete_packet"]
    p.log.write_text("")
    public_receipt(p, complete, p.view["view_images"])
    wire.verify(p.root, p.event["event_id"], p.prepared)
    from event_trigger.launcher.evidence_api import query

    result = query(
        p.root,
        p.worker,
        p.event["event_id"],
        p.prepared["view_sha256"],
        dict(kind="history", steps=[1952], cameras=["cam_left_wrist"], fields=[]),
    )
    assert result["view_images"] == []
    assert result["data"]["selections"][0]["reader"]["reuse_delivered_acks"] == [1952]
    cropped = query(
        p.root,
        p.worker,
        p.event["event_id"],
        p.prepared["view_sha256"],
        dict(
            kind="history",
            steps=[1952],
            cameras=["cam_left_wrist"],
            fields=[],
            crop=[0, 0, 6, 8],
            scale=2,
        ),
    )
    assert len(cropped["view_images"]) == 1


def test_worker_spawn_metadata_uses_configured_contract_and_xhigh_default(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    event(root, 0)
    assert d.step(root)["worker_spawn"] == dict(
        model="gpt-6.1-sol", reasoning_effort="xhigh"
    )
    config = d.read(root / "config.json")
    config["agent"].update(model="configured-model", effort="high")
    atomic(root / "config.json", config)
    assert d.worker_spawn_contract(root) == dict(
        model="configured-model", reasoning_effort="high"
    )
    for name in ("COORDINATOR_V2_PROMPT.txt", "COORDINATOR_PARKED_PROMPT.txt"):
        prompt = (PROJECT_ROOT / "config" / name).read_text()
        assert (
            "model=metadata.worker_spawn.model,reasoning_effort=metadata.worker_spawn.reasoning_effort"
            in prompt
        )
        assert "reasoning_effort='high'" not in prompt
