"""Actual history selected by the actor, without sampling or fixed groups."""

from copy import deepcopy
import json

from PIL import Image
import pytest

from event_trigger.launcher import evidence_api as api, bounded_delivery as wire
from event_trigger.launcher.local_channel import atomic
from test_evidence_api import pending, snapshot
from test_evidence_transport import transport, supplement, public_receipt


@pytest.fixture
def continuous(pending):
    p = pending
    rows = []
    for ack in range(1950, 1960):
        row = deepcopy(p.rows[0])
        row.update(before_step_id=ack - 1, after_step_id=ack)
        row["executed_action"] = [ack + n / 100 for n in range(14)]
        for n, item in enumerate(row["after_images"]):
            path = (
                p.root
                / "episode/rollout/experience/transitions"
                / f"step_{ack:06d}"
                / (item["camera"] + ".png")
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (12, 10), (ack % 255, n * 50, 20)).save(path)
            item["path"] = str(path)
        rows.append(row)
    atomic(p.manifest, dict(episode_id="this-episode", transitions=rows))
    p.rows = rows
    return p


def test_nine_frame_interval_keeps_every_ack_and_actions_once_for_multiple_cameras(
    continuous,
):
    p = continuous
    before = snapshot(p.root)
    result = p.call(
        dict(kind="history", range=[1950, 1958], cameras=["cam_high", "cam_left_wrist"])
    )
    assert result["evidence"]["status"] == "ok"
    assert [
        row["after_step_id"] for row in result["data"]["acknowledged_operations"]
    ] == list(range(1950, 1959))
    assert len(result["view_images"]) == 2
    for selected in result["data"]["selections"]:
        assert [row["ack"] for row in selected["reader"]["actual_frames"]] == list(
            range(1950, 1959)
        )
        assert "acknowledged_operations" not in selected
    assert snapshot(p.root) == before
    assert "forbidden_object_fact" not in json.dumps(result)


def test_actions_only_and_optional_index_are_independent_actor_choices(continuous):
    p = continuous
    result = p.call(
        dict(
            kind="history",
            range=[1950, 1958],
            images=False,
            fields=["executed_action", "before_eef", "after_eef"],
        )
    )
    assert not result["view_images"]
    assert len(result["data"]["acknowledged_operations"]) == 9
    assert (
        result["data"]["acknowledged_operations"][0]["executed_action"]
        == p.rows[0]["executed_action"]
    )
    index = p.call(dict(kind="history_index"))
    assert index["data"]["record_count"] == 10 and not index["view_images"]
    assert not (p.native / "decision.json").exists()


def test_capacity_returns_estimate_and_agent_can_adjust_without_a_grouping_policy(
    continuous, monkeypatch
):
    from event_trigger.launcher import history_access

    p = continuous
    monkeypatch.setattr(history_access, "MAX_PIXELS", 50)
    rejected = p.call(dict(kind="history", range=[1950, 1958], cameras=["cam_high"]))
    error = rejected["evidence"]["error"]
    assert error["code"] == "response_too_large" and error["estimated_pixels"] > 50
    assert rejected["view_images"] == [] and rejected["data"] is None
    selected = p.call(
        dict(kind="history", steps=[1952], cameras=["cam_high"], crop=[0, 0, 2, 2])
    )
    assert selected["evidence"]["status"] == "ok"
    assert not (p.root / "delegation/evidence_blocked.json").exists()
    assert not (p.native / "decision.json").exists()


def test_missing_ack_and_future_ack_never_silently_sample_or_fill(continuous):
    p = continuous
    assert (
        p.call(dict(kind="history", range=[1950, 1960]))["evidence"]["status"]
        == "error"
    )
    assert (
        p.call(dict(kind="history", range=[1949, 1952]))["evidence"]["error"]["code"]
        == "ack_not_recorded"
    )


def test_exact_cropped_representation_reuses_only_after_actual_public_delivery(
    transport,
):
    p = transport
    request = dict(
        kind="history",
        steps=[1952],
        cameras=["cam_left_wrist"],
        crop=[0, 0, 6, 8],
        scale=2,
    )
    first, saved, _ = supplement(p, request)
    assert saved["images"]
    cache = (
        p.root
        / "delegation/workers"
        / p.worker
        / "evidence/context_0_0/context/image_receipts.json"
    )
    assert not cache.exists()
    public_receipt(p, saved["complete_packet"], saved["complete_packet"]["view_images"])
    wire.verify(p.root, p.event["event_id"], p.prepared)
    assert (
        json.loads(cache.read_text())["images"] == []
    )  # Crop is not a full source frame.
    _, again, _ = supplement(p, request)
    assert again["images"] == []
    assert again["complete_packet"]["evidence"]["status"] == "reuse"


def test_current_loading_frame_crop_is_not_suppressed_by_its_delivered_full_view(
    transport,
):
    p = transport
    request = dict(
        kind="history", steps=[1959], camera="cam_high", crop=[0, 0, 6, 8], scale=2
    )
    _, saved, _ = supplement(p, request)
    data = saved["complete_packet"]["data"]
    assert saved["images"]
    assert data["selections"][0]["reader"]["actual_frames"] == [dict(ack=1959)]
    assert data["selections"][0]["reader"]["reuse_delivered_acks"] == []
    public_receipt(p, saved["complete_packet"], saved["complete_packet"]["view_images"])
    wire.verify(p.root, p.event["event_id"], p.prepared)
    _, again, _ = supplement(p, request)
    assert (
        again["images"] == []
        and again["complete_packet"]["evidence"]["status"] == "reuse"
    )


def test_current_full_frame_without_a_new_crop_or_scale_remains_reused(transport):
    p = transport
    result = p.call(
        dict(
            kind="history",
            steps=[1959],
            camera="cam_high",
            crop=[0, 0, 12, 10],
            scale=1,
        )
    )
    assert result["view_images"] == []
    assert result["data"]["selections"][0]["reader"]["reuse_delivered_acks"] == [1959]
