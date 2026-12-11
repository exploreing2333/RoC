"""Actual stream selection preserves causality, resolution and delivery semantics."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from event_trigger.policy_agent.robodojo.skill.evidence_tool import collect, respond
from event_trigger.policy_agent.robodojo.skill.interaction_images import InteractionImages
from synthetic_substeps import ArchiveFixture, CAMERAS
from test_interaction_images import InteractionImageTests


@pytest.fixture
def recorded(tmp_path):
    fixture = InteractionImageTests()
    fixture.setUp()
    output = tmp_path / "runtime/episode/rollout"
    output.mkdir(parents=True)
    packet = dict(
        fixture.packet,
        request_id="current",
        system05=dict(current_subtask="Press the button one time."),
        full_observation_path=str(output / "observations/0001/observation.json"),
    )
    source = Path(packet["full_observation_path"])
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(packet))
    (output / "experience").mkdir()
    # Put the actual sensor files inside this episode's evidence boundary.
    for row in fixture.rows:
        for image in row["after_images"]:
            path = output / "frames" / Path(image["path"]).name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(Path(image["path"]).read_bytes())
            image["path"] = str(path)
    (output / "experience/manifest.json").write_text(
        json.dumps(dict(episode_id=packet["episode_id"], transitions=fixture.rows))
    )
    for row in fixture.rows:
        ack = row["after_step_id"]
        folder = output / f"actor_rgb/ack_{ack:06d}"
        folder.mkdir(parents=True)
        sources = []
        for im in row["after_images"]:
            path = folder / (im["camera"] + ".png")
            Image.new("RGB", (16, 16), (ack * 25, 123, 45)).save(path)
            sources.append(
                dict(
                    camera=im["camera"],
                    path=str(path),
                    width=16,
                    height=16,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        (folder / "index.json").write_text(
            json.dumps(
                dict(
                    protocol="actual_detail_rgb_v1",
                    episode_id="one",
                    ack=ack,
                    complete=True,
                    cameras=sources,
                    physics_step=ack * 10,
                    capture_phase="actual ACK",
                    rendering="actual detail",
                )
            )
        )
    capture = lambda: {cam: np.full((8, 8, 3), 100, dtype=np.uint8) for cam in CAMERAS}
    recorder = ArchiveFixture(output, "one", lambda: 4, 0.004, capture)
    for tick in range(38, 41):
        recorder.tick(tick)
    recorder.finish_ack()
    fixture.packet = packet
    yield fixture, output, tmp_path
    fixture.doCleanups()


def run(recorded, selection):
    f, output, tmp = recorded
    response, paths = collect(
        dict(selections=[selection]),
        f.rows,
        step=6,
        directory=tmp / "scratch",
        context=(output, f.packet),
    )
    return json.loads(response["contentItems"][0]["text"]), paths


def test_actual_detail_and_normalized_crop_keep_all_selected_acks(recorded):
    data, paths = run(
        recorded,
        dict(
            steps=[2, 3, 4, 5],
            camera="cam_high",
            stream="detail",
            normalized_crop=[0, 0, 0.5, 0.5],
        ),
    )
    selected = data["records"][0]["selections"][0]["reader"]
    assert [r["ack"] for r in selected["actual_frames"]] == [2, 3, 4, 5]
    assert all(r["width"] == 16 for r in selected["actual_frames"])
    assert selected["stream"] == "detail" and len(paths) == 1
    f, _, tmp = recorded
    images = InteractionImages(tmp / "receipts.json")
    images.prepare(f.packet, f.rows, current_attached=True)
    images.record_region(paths[0])
    assert images.regions and not images.sent
    assert next(iter(images.regions.values()))["crop"] == [0, 0, 4, 4]


def test_substep_index_and_selected_ticks_do_not_create_observations(recorded):
    data, paths = run(
        recorded, dict(steps=[4], camera="cam_high", stream="substeps", images=False)
    )
    item = data["records"][0]["selections"][0]
    assert item["index"][0]["physics_ticks"] == [38, 40] and not paths
    data, paths = run(
        recorded, dict(steps=[4], camera="cam_high", stream="substeps", ticks=[38, 40])
    )
    assert data["records"][0]["selections"][0]["actual_frames"] == [
        dict(ack=4, physics_step=38),
        dict(ack=4, physics_step=40),
    ]
    assert len(paths) == 1
    with pytest.raises(ValueError, match="recorded"):
        run(recorded, dict(steps=[4], camera="cam_high", stream="substeps", ticks=[41]))


def test_mixed_evidence_query_keeps_fields_and_accepts_explicit_no_images(recorded):
    data, paths = run(
        recorded,
        dict(
            steps=[3, 4],
            camera="cam_high",
            stream="detail",
            fields=["after_step_id", "after_eef"],
        ),
    )
    assert len(paths) == 1
    assert (
        data["records"][0]["acknowledged_operations"][0]["after_eef"]["left"][
            "position"
        ][2]
        == 0.3
    )
    data, paths = run(
        recorded, dict(steps=[3, 4], arm="left", fields=["after_eef"], images=False)
    )
    assert len(data["records"][0]) == 2 and not paths
    data, paths = run(
        recorded, dict(steps=[4], camera="cam_high", stream="substeps", index=True)
    )
    assert data["records"][0]["selections"][0]["status"] == "index_only" and not paths


def test_changed_detail_or_cross_episode_or_future_selection_is_rejected(recorded):
    _, output, _ = recorded
    with pytest.raises(ValueError, match="current actual ACK"):
        run(recorded, dict(steps=[7], camera="cam_high", stream="detail"))
    path = output / "actor_rgb/ack_000004/cam_high.png"
    Image.new("RGB", (16, 16), "black").save(path)
    with pytest.raises(ValueError, match="hash"):
        run(recorded, dict(steps=[4], camera="cam_high", stream="detail"))
    path = output / "actor_rgb/ack_000003/index.json"
    data = json.loads(path.read_text())
    data["episode_id"] = "another"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="binding"):
        run(recorded, dict(steps=[3], camera="cam_high", stream="detail"))


def test_automatic_selected_region_uses_actual_detail_without_extra_review(recorded):
    f, _, tmp = recorded
    images = InteractionImages(tmp / "receipts.json")
    images.prepare(f.packet, f.rows, current_attached=True)
    _, paths = run(
        recorded, dict(steps=[2], camera="cam_high", crop=[0, 0, 4, 4], scale=4)
    )
    images.record_region(paths[0])
    result = images.prepare(f.packet, f.rows, current_attached=True)
    assert len(result) == 2 and result[0]["stream"] == "detail"
    sources = json.loads(Path(result[0]["path"] + ".sources.json").read_text())[
        "source_images"
    ]
    # Retain the explicitly selected earlier ACK and the current endpoint,
    # alongside the unchanged 3/4/5 motion landmarks, all from real detail RGB.
    assert [s["ack"] for s in sources] == [2, 3, 4, 5, 6]
    assert all("actor_rgb" in s["path"] for s in sources)
    assert not images.sent


def live_request(recorded):
    f, output, tmp = recorded
    replies = []
    delivery = InteractionImages(tmp / "live_image_receipts.json")
    delivery.prepare(f.packet, f.rows, current_attached=True)
    policy = SimpleNamespace(
        agent_workspace=tmp,
        transport=SimpleNamespace(
            reply=lambda identifier, result: replies.append(result)
        ),
        _interaction_images=delivery,
    )
    internal = {k: v for k, v in f.packet.items() if k != "full_observation_path"}
    rollout = SimpleNamespace(
        tick=6,
        request=f.packet,
        session=SimpleNamespace(
            output=output,
            packet=internal,
            request_id=f.packet["request_id"],
            _experience=f.rows,
        ),
    )
    return policy, rollout, replies


@pytest.mark.parametrize("stream", ["detail", "substeps"])
def test_live_dispatch_uses_published_request_not_internal_session_packet(
    recorded, stream
):
    policy, rollout, replies = live_request(recorded)
    assert "full_observation_path" not in rollout.session.packet
    receipt = respond(
        policy,
        rollout,
        dict(
            id=1,
            params=dict(
                arguments=dict(
                    selections=[dict(steps=[4], camera="cam_high", stream=stream)]
                )
            ),
        ),
    )
    assert receipt == dict(success=True, images=1, physical_actions=0)
    data = json.loads(replies[0]["contentItems"][0]["text"])
    assert data["records"] and len(data["image_paths"]) == 1
    assert not policy._interaction_images.sent


def test_live_dispatch_rejects_a_stale_published_request_without_reading(recorded):
    policy, rollout, replies = live_request(recorded)
    rollout.session.request_id = "a-new-review"
    receipt = respond(
        policy,
        rollout,
        dict(
            id=1,
            params=dict(
                arguments=dict(
                    selections=[dict(steps=[4], camera="cam_high", stream="detail")]
                )
            ),
        ),
    )
    data = json.loads(replies[0]["contentItems"][0]["text"])
    assert not receipt["success"] and not data["image_paths"]
    assert data["records"][0]["status"] == "error"
    assert "current native review" in data["records"][0]["error"]


def test_capacity_failure_is_visible_in_records_with_actionable_limits(
    recorded, monkeypatch
):
    from event_trigger.launcher import history_access

    monkeypatch.setattr(history_access, "MAX_PIXELS", 1)
    policy, rollout, replies = live_request(recorded)
    receipt = respond(
        policy,
        rollout,
        dict(
            id=1,
            params=dict(
                arguments=dict(
                    selections=[dict(steps=[4], camera="cam_high", stream="substeps")]
                )
            ),
        ),
    )
    data = json.loads(replies[0]["contentItems"][0]["text"])
    assert not receipt["success"] and not data["image_paths"]
    failure = data["records"][0]
    assert (
        failure["status"] == "error" and failure["error_code"] == "response_too_large"
    )
    assert (
        failure["details"]["estimated_pixels"]
        > failure["details"]["capacity_pixels"]
        == 1
    )


def test_partial_batch_preserves_successful_pixels_and_independent_records(recorded):
    policy, rollout, replies = live_request(recorded)
    receipt = respond(
        policy,
        rollout,
        dict(
            id=1,
            params=dict(
                arguments=dict(
                    selections=[
                        dict(steps=[4], camera="cam_high", stream="detail"),
                        dict(steps=[3], camera="cam_high", stream="substeps"),
                        dict(steps=[5], fields=["after_step_id"]),
                    ]
                )
            ),
        ),
    )
    data = json.loads(replies[0]["contentItems"][0]["text"])
    assert not receipt["success"] and receipt["images"] == 1
    assert len(data["records"]) == 3 and len(data["image_paths"]) == 1
    assert data["records"][0]["selections"][0]["status"] == "ok"
    assert data["records"][1]["error_code"] == "substeps_not_recorded"
    assert data["records"][1]["selection_index"] == 1
    assert data["records"][2] == [{"after_step_id": 5}]
    assert Path(data["image_paths"][0]).is_file()
    assert not policy._interaction_images.sent


@pytest.mark.parametrize("scale", [0, 1, 2])
def test_recording_capabilities_do_not_advertise_disabled_streams(tmp_path, scale):
    from event_trigger.policy_agent.robodojo.skill.working_memory import evidence_access

    native = SimpleNamespace(actor_rgb_scale=scale)
    access = evidence_access(tmp_path, native)
    assert access["stream_recording"] == dict(
        ack=True, detail=scale > 0, substeps=False
    )
    assert "stream_recording" not in evidence_access(tmp_path)


def test_single_stream_returns_advertised_after_images_for_the_requested_camera(
    recorded,
):
    result, paths = run(
        recorded,
        dict(
            acks=[[3, 4]],
            camera="cam_high",
            fields=["after_images"],
            crop=[0, 0, 4, 4],
            scale=4,
            images=True,
        ),
    )
    assert len(paths) == 1
    operations = result["records"][0]["acknowledged_operations"]
    assert [row["after_step_id"] for row in operations] == [3, 4]
    for row in operations:
        assert [im["camera"] for im in row["after_images"]] == ["cam_high"]
        assert Path(row["after_images"][0]["path"]).is_file()
