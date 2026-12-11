"""Public RGB measurement, delivery, and cost contracts without a model or scene."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from event_trigger.detail_rgb import DetailRGB
from synthetic_substeps import ArchiveFixture, CAMERAS
from event_trigger.launcher import bounded_delivery as wire, evidence_api as api
from test_evidence_api import pending, write
from test_evidence_transport import transport, supplement, public_receipt
from test_rgb_edge import scene, POINTS


def pixels(shift):
    return (scene(shift) * 255).astype(np.uint8)


def setup_edges(p, shifts=(0, 0.85, 0)):
    for row, shift in zip(p.rows, shifts):
        for source in row["after_images"]:
            Image.fromarray(pixels(shift)).save(source["path"])


def compare(**kw):
    return dict(
        kind="compare_observations",
        steps=[1951, 1952, 1959],
        camera="cam_high",
        reference=dict(ack=1951),
        points=POINTS,
        **kw,
    )


def test_subpixel_effect_is_measured_without_images_or_success_labels(pending):
    p = pending
    setup_edges(p)
    queue = (p.root / "queue.json").read_bytes()
    result = p.call(compare())
    assert result["evidence"]["status"] == "ok", result
    assert result["view_images"] == []
    data = result["data"]
    assert data["summary"]["selected"] == data["summary"]["measured"] == 3
    assert data["summary"]["maximum"]["displacement_px"] == pytest.approx(0.85, abs=0.1)
    assert data["summary"]["maximum"]["motion_resolution"] == "resolved_positive"
    assert data["summary"]["first"]["motion_resolution"] == "within_estimated_spread"
    assert data["summary"]["last"]["displacement_px"] == pytest.approx(0, abs=0.1)
    assert "samples" not in data
    saved = p.call(dict(kind="record", record_id=data["record_id"]))
    assert len(saved["data"]["record"]["samples"]) == 3
    assert all(
        "forbidden_object_fact" not in str(row)
        for row in saved["data"]["record"]["samples"]
    )
    assert (p.root / "queue.json").read_bytes() == queue and not (
        p.folder / "staged.json"
    ).exists()
    assert len(json.dumps(result)) < len(json.dumps(p.call(compare(samples=True))))


def test_unobservable_region_is_unknown_not_zero(pending):
    p = pending
    setup_edges(p)
    Image.new("RGB", (64, 80), "black").save(p.rows[1]["after_images"][0]["path"])
    data = p.call(compare(samples=True))["data"]
    assert data["summary"]["unavailable"] == 1
    assert data["sample_columns"] == [
        "ack",
        "physics_step",
        "displacement_px",
        "spread_px",
        "status",
    ]
    assert data["samples"][1][2] is None
    assert data["samples"][1][4] == "unavailable"
    result = p.call(dict(compare(), reference=dict(ack=1952)))
    assert result["evidence"]["status"] == "ok"
    assert result["data"]["summary"]["measured"] == 0
    assert result["data"]["reference_error"]


def test_parallel_reference_separates_common_motion_from_relative_motion(pending):
    p = pending
    for row, common, local in zip(p.rows, (0, 0.8, 0), (0, 0.6, 0)):
        rgb = pixels(common)
        rgb[:, :32] = pixels(common + local)[:, :32]
        Image.fromarray(rgb).save(row["after_images"][0]["path"])
    request = dict(
        compare(),
        points=[18 / 63, 24 / 79, 18 / 63, 38 / 79],
        anchor_points=[48 / 63, 24 / 79, 48 / 63, 38 / 79],
    )
    data = p.call(request)["data"]
    assert data["summary"]["maximum"]["displacement_px"] == pytest.approx(0.6, abs=0.15)
    # A nonzero estimate can still be smaller than the combined uncertainty.
    # Retain its numeric value without presenting it as a resolved movement.
    assert data["summary"]["maximum"]["motion_resolution"] == "within_estimated_spread"
    full = json.loads(Path(data["full_record_path"]).read_text())
    assert full["samples"][1]["displacement_px"] != 0
    assert full["samples"][1]["motion_resolution"] == "within_estimated_spread"
    request["anchor_points"] = [48 / 63, 38 / 79, 48 / 63, 24 / 79]
    assert p.call(request)["data"]["summary"]["measured"] == 0


def test_neutral_fixed_support_anchor_preserves_relative_motion_under_illumination(
    pending,
):
    p = pending
    for row, common, local, gain in zip(
        p.rows, (0, 0.8, 0), (0, 0.6, 0), (1.0, 0.8, 1.0)
    ):
        rgb = scene(common + local)
        rgb[:, 32:] = scene(common, colors=((0.35, 0.35, 0.35), (0.9, 0.9, 0.9)))[
            :, 32:
        ]
        Image.fromarray(np.round((rgb * gain + 0.02) * 255).astype(np.uint8)).save(
            row["after_images"][0]["path"]
        )
    request = dict(
        compare(),
        points=[18 / 63, 24 / 79, 18 / 63, 38 / 79],
        anchor_points=[48 / 63, 24 / 79, 48 / 63, 38 / 79],
    )
    data = p.call(request)["data"]
    assert data["measurement_status"] == "relative_measured"
    assert data["reference_status"]["target"]["feature_mode"] == "chromatic"
    assert data["reference_status"]["anchor"]["feature_mode"] == "luminance"
    assert data["summary"]["maximum"]["displacement_px"] == pytest.approx(0.6, abs=0.16)


def test_missing_anchor_keeps_target_measurement_without_fabricating_relative_zero(
    pending,
):
    p = pending
    for row, shift in zip(p.rows, (0, 0.8, 0)):
        rgb = pixels(shift)
        rgb[:, 32:] = 190
        Image.fromarray(rgb).save(row["after_images"][0]["path"])
    data = p.call(
        dict(
            compare(samples=True),
            points=[18 / 63, 24 / 79, 18 / 63, 38 / 79],
            anchor_points=[48 / 63, 24 / 79, 48 / 63, 38 / 79],
        )
    )["data"]
    assert data["measurement_status"] == "unavailable"
    assert data["reference_status"]["target"]["status"] == "ready"
    assert data["reference_status"]["anchor"]["status"] == "unavailable"
    assert data["component_measurements"] == dict(target=3, anchor=0, combined=0)
    assert all(row[2] is None for row in data["samples"])
    full = json.loads(Path(data["full_record_path"]).read_text())
    assert full["samples"][1]["target_image_displacement_px"] == pytest.approx(
        0.8, abs=0.1
    )
    assert "anchor:" in data["reference_error"]


def test_actual_substep_transient_survives_equal_endpoints_without_rgb_delivery(
    pending,
):
    p = pending
    tick = [0]

    def rgb():
        tick[0] += 1
        return {camera: pixels(0.9 if tick[0] == 2 else 0) for camera in CAMERAS}

    recorder = ArchiveFixture(
        p.root / "episode/rollout", "this-episode", lambda: 1952, 0.004, rgb
    )
    for t in (1001, 1002, 1003):
        recorder.tick(t)
    recorder.finish_ack()
    request = dict(
        kind="compare_observations",
        stream="substeps",
        steps=[1952],
        camera="cam_high",
        reference=dict(ack=1952, tick=1001),
        points=POINTS,
        samples=True,
    )
    result = p.call(request)
    data = result["data"]
    assert result["view_images"] == [] and data["summary"]["measured"] == 3
    assert data["summary"]["maximum"]["physics_step"] == 1002
    assert (
        data["reference"]["capture_phase"]
        == "after_actual_scene_step_before_task_scoring"
    )
    assert data["samples"][0][:2] == [1952, 1001]
    assert data["summary"]["last"]["displacement_px"] == pytest.approx(0, abs=0.1)
    request["tick_range"] = [1002, 1003]
    assert p.call(request)["evidence"]["error"]["code"] == "invalid_reference"


def test_full_measurement_table_avoids_repeated_provenance_without_sampling(pending):
    p = pending
    counter = [0]

    def rgb():
        counter[0] += 1
        return {
            camera: pixels(0.85 if 50 <= counter[0] <= 65 else 0) for camera in CAMERAS
        }

    recorder = ArchiveFixture(
        p.root / "episode/rollout", "this-episode", lambda: 1952, 0.004, rgb
    )
    for tick in range(1001, 1180):
        recorder.tick(tick)
    recorder.finish_ack()
    result = p.call(
        dict(
            kind="compare_observations",
            stream="substeps",
            steps=[1952],
            camera="cam_high",
            reference=dict(ack=1952, tick=1001),
            points=POINTS,
            samples=True,
        )
    )
    assert result["evidence"]["status"] == "ok" and result["view_images"] == []
    data = result["data"]
    record = json.loads(Path(data["full_record_path"]).read_text())
    assert len(data["samples"]) == len(record["samples"]) == 179
    assert [row[1] for row in data["samples"]] == list(range(1001, 1180))
    assert [row[2] for row in data["samples"]] == [
        row["displacement_px"] for row in record["samples"]
    ]
    assert len(json.dumps(result).encode()) < api.MAX_DATA_BYTES
    assert len(json.dumps(data["samples"])) < len(json.dumps(record["samples"])) / 5


def capture_detail(p, ack=1959):
    recorder = DetailRGB(
        p.root / "episode/rollout",
        "this-episode",
        lambda: {camera: np.zeros((20, 24, 3), np.uint8) for camera in CAMERAS},
    )
    recorder.record(ack, 5000)
    return recorder


def test_current_detail_stream_is_delivered_and_reused_only_after_transport(transport):
    p = transport
    capture_detail(p)
    request = dict(
        kind="history", steps=[1959], camera="cam_high", stream="detail", fields=[]
    )
    _, saved, _ = supplement(p, request)
    packet = saved["complete_packet"]
    assert len(packet["view_images"]) == 1
    assert len(p.call(request)["view_images"]) == 1  # Preparing is not delivery.
    public_receipt(p, packet, packet["view_images"])
    wire.verify(p.root, p.event["event_id"], p.prepared)
    assert p.call(request)["view_images"] == []
    assert len(p.call(dict(request, crop=[0, 0, 12, 12]))["view_images"]) == 1
    from event_trigger.launcher.path_presentation import expand

    cache = (
        Path(expand(packet)["evidence"]["recipient_evidence_directory"])
        / "context/image_receipts.json"
    )
    saved_cache = json.loads(cache.read_text())
    saved_cache["generation"] = "old"
    cache.write_text(json.dumps(saved_cache))
    assert len(p.call(request)["view_images"]) == 1


def test_detail_pixels_and_episode_are_checked_before_delivery(pending):
    p = pending
    capture_detail(p)
    request = dict(
        kind="history", steps=[1959], camera="cam_high", stream="detail", fields=[]
    )
    path = p.root / "episode/rollout/actor_rgb/ack_001959/index.json"
    saved = json.loads(path.read_text())
    saved["episode_id"] = "other"
    write(path, saved)
    assert p.call(request)["evidence"]["error"]["code"] == "invalid_detail_record"
    saved["episode_id"] = "this-episode"
    write(path, saved)
    Image.new("RGB", (24, 20), "white").save(saved["cameras"][0]["path"])
    assert p.call(request)["evidence"]["error"]["code"] == "image_changed"


def test_normalized_detail_crop_does_not_need_a_full_image_lookup(pending):
    p = pending
    capture_detail(p)
    request = dict(
        kind="history",
        steps=[1959],
        camera="cam_high",
        stream="detail",
        fields=[],
        normalized_crop=[0.25, 0.25, 0.75, 0.75],
    )
    result = p.call(request)
    assert len(result["view_images"]) == 1
    with Image.open(result["view_images"][0]["path"]) as im:
        assert im.size == (12, 30)  # Half of 24x20, plus the label.
    assert (
        p.call(dict(request, crop=[0, 0, 1, 1]))["evidence"]["error"]["code"]
        == "invalid_crop"
    )


def test_mixed_batch_images_have_one_proved_delivery_and_duplicate_requests_reuse(
    transport,
):
    p = transport
    setup_edges(p)
    capture_detail(p)
    request = dict(
        kind="batch",
        requests=[
            dict(
                kind="history",
                steps=[1959],
                camera="cam_high",
                stream="detail",
                fields=[],
            ),
            compare(images=True),
            compare(images=True),
        ],
    )
    _, saved, _ = supplement(p, request)
    packet = saved["complete_packet"]
    assert len(packet["view_images"]) == 2
    assert packet["data"]["results"][2]["reuse_batch_result"] == 1
    public_receipt(p, packet, packet["view_images"])
    wire.verify(p.root, p.event["event_id"], p.prepared)
    _, reused, _ = supplement(p, request)
    assert reused["complete_packet"]["view_images"] == []


def test_batch_combines_actions_and_measurements_with_one_binding_and_admission(
    pending, monkeypatch
):
    from event_trigger.launcher import delegated_budget

    p = pending
    setup_edges(p)
    calls = []
    monkeypatch.setattr(
        delegated_budget, "require_admission", lambda *a, **k: calls.append(k)
    )
    result = p.call(
        dict(
            kind="batch",
            requests=[
                dict(
                    kind="history",
                    steps=[1951, 1952, 1959],
                    images=False,
                    fields=["executed_action"],
                ),
                compare(),
                dict(kind="history", steps=[1951], camera="cam_high", stream="detail"),
            ],
        )
    )
    assert len(calls) == 1 and result["view_images"] == []
    assert [r["status"] for r in result["data"]["results"]] == ["reuse", "ok", "error"]
    assert len(result["data"]["results"][0]["data"]["acknowledged_operations"]) == 3
    assert not (p.folder / "staged.json").exists()


def test_batch_capacity_counts_final_packet_and_no_partial_images(pending, monkeypatch):
    from event_trigger.launcher import history_access

    p = pending
    monkeypatch.setattr(history_access, "MAX_PIXELS", 500)
    result = p.call(
        dict(
            kind="batch",
            requests=[
                dict(kind="history", steps=[1951], camera="cam_high", fields=[]),
                dict(kind="history", steps=[1952], camera="cam_high", fields=[]),
            ],
        )
    )
    assert result["evidence"]["error"]["code"] == "response_too_large"
    assert result["evidence"]["error"]["estimated_pixels"] == 720
    assert result["data"] is None and result["view_images"] == []
    assert not list((p.root / "delegation").rglob("image_receipts.json"))


def test_optional_capture_is_immutable_and_failure_is_not_control_failure(tmp_path):
    calls = []

    def rgb():
        calls.append(1)
        return {camera: np.zeros((8, 10, 3), np.uint8) for camera in CAMERAS}

    recorder = DetailRGB(tmp_path, "one-episode", rgb)
    recorder.record(1, 100)
    recorder.record(1, 100)
    assert calls == [1]
    index = json.loads((tmp_path / "actor_rgb/ack_000001/index.json").read_text())
    assert (
        index["physics_step"] == 100
        and index["capture_phase"] == "actual_ack_observation"
    )

    def broken():
        raise OSError("unavailable")

    recorder.capture = broken
    recorder.record(2, 101)
    assert (
        recorder.error and not (tmp_path / "actor_rgb/ack_000002/index.json").exists()
    )


def test_direct_commit_publishes_receipt_without_extra_motion():
    from test_successor_recurrence import (
        transaction,
        act,
        complete_response,
        handoff_response,
    )

    with transaction() as (session, tools):
        old = session._condition_summary()["instance_id"]
        act(tools, complete_response(session))
        before = session.task.take_action_cnt
        act(tools, handoff_response(session))
        assert session.task.take_action_cnt == before
        journal = json.loads((session.output / "stage_commits.json").read_text())
        assert len(journal) == 1 and journal[0]["evidence"]["instance_id"] == old
        assert journal[0]["source"] == "verified_provider_commit"
        assert (
            not session.semantic_patches
        )  # Direct handoff used to be absent from memory.


def test_normal_commit_publishes_the_same_journal_and_provider_failure_does_not(
    monkeypatch,
):
    from test_successor_recurrence import transaction, PRESS
    from test_combined_semantic_review import ready, decide

    with transaction(successor=PRESS) as (session, tools):
        decision = ready(session, tools)
        decide(tools, **decision)
        journal = json.loads((session.output / "stage_commits.json").read_text())
        assert len(journal) == 1 and len(session.semantic_patches) == 1
        assert (
            journal[0]["evidence"]["instance_id"]
            == session.semantic_patches[0]["evidence"]["instance_id"]
        )
    with transaction(successor=PRESS) as (session, tools):
        decision = ready(session, tools)
        calls = []

        def reject(**kwargs):
            calls.append(kwargs)
            raise RuntimeError("Synthetic provider failed before commit")

        monkeypatch.setattr(session.model.conditioner, "repair_semantic_state", reject)
        with pytest.raises(Exception, match="Synthetic provider failed"):
            decide(tools, **decision)
        assert len(calls) == 1 and not (session.output / "stage_commits.json").exists()


def test_journal_and_legacy_receipts_deduplicate_without_merging_repeated_labels(
    tmp_path,
):
    from event_trigger.engine.stage_journal import record
    from event_trigger.launcher.stage_memory import receipts

    output = tmp_path / "episode/rollout"
    output.mkdir(parents=True)
    session = SimpleNamespace(output=output, task=SimpleNamespace(take_action_cnt=5))
    for idx in range(2):
        condition = SimpleNamespace(
            planner_committed_idx=idx + 1,
            current_subtask="Repeat",
            execution_history=["Repeat"] * (idx + 1),
        )
        ev = dict(instance_id=f"s{idx}_idx{idx}", entire_subtask_complete=True)
        record(session, condition, ev)
        record(session, condition, ev)
    journal = json.loads((output / "stage_commits.json").read_text())
    write(output / "semantic_patches.json", [journal[0]])
    cards = receipts(tmp_path)
    assert len(cards) == 2 and [c["stage_instance"] for c in cards] == [
        "s0_idx0",
        "s1_idx1",
    ]
    assert all(c["completed_subtask"] == "Repeat" for c in cards)
