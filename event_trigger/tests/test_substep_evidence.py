import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
from PIL import Image

from synthetic_substeps import ArchiveFixture, CAMERAS
from test_evidence_api import pending, snapshot
from test_evidence_transport import transport, supplement, public_receipt


@pytest.fixture
def captured(pending):
    p = pending
    tick = [0]

    def rgb():
        tick[0] += 1
        return {
            camera: np.full((10, 12, 3), tick[0] * 20, np.uint8) for camera in CAMERAS
        }

    recorder = ArchiveFixture(
        p.root / "episode/rollout", "this-episode", lambda: 1952, 0.004, rgb
    )
    for physical in range(1001, 1005):
        recorder.tick(physical)
    recorder.finish_ack()
    p.archive = p.root / "episode/rollout/substep_rgb/ack_001952.zip"
    return p


def query(**values):
    return dict(kind="substeps", steps=[1952], camera="cam_high", **values)


def test_tick_index_and_exact_agent_selected_crop_leave_native_state_unchanged(
    captured,
):
    p = captured
    before = snapshot(p.root)
    index = p.call(query(images=False))
    assert index["evidence"]["status"] == "ok" and index["view_images"] == []
    assert index["data"]["selections"][0]["index"][0]["physics_ticks"] == [1001, 1004]
    result = p.call(query(ticks=[1002, 1004], crop=[0, 0, 6, 8], scale=2))
    assert result["evidence"]["status"] == "ok" and len(result["view_images"]) == 1
    selection = result["data"]["selections"][0]
    assert selection["actual_frames"] == [
        dict(ack=1952, physics_step=1002),
        dict(ack=1952, physics_step=1004),
    ]
    with Image.open(result["view_images"][0]["path"]) as image:
        assert image.size == (24, 36)
        assert image.getpixel((0, 20)) == (40, 40, 40) and image.getpixel((12, 20)) == (
            80,
            80,
            80,
        )
    assert snapshot(p.root) == before
    assert not (p.folder / "staged.json").exists()


@pytest.mark.parametrize(
    "query_request,code",
    [
        (dict(kind="substeps", steps=[9999], camera="cam_high"), "future_ack"),
        (query(tick_range=[1001, 10**12]), "physics_tick_not_recorded"),
        (query(ticks=[1006]), "physics_tick_not_recorded"),
        (query(crop=[0, 0, 100, 100]), "invalid_crop"),
        (dict(kind="substeps", steps=[1952]), "invalid_camera_or_arm"),
    ],
)
def test_invalid_substep_request_is_data_not_host_exit(captured, query_request, code):
    p = captured
    result = p.call(query_request)
    assert (
        result["evidence"]["status"] == "error"
        and result["evidence"]["error"]["code"] == code
    )
    assert not (p.folder / "staged.json").exists()


def test_missing_or_broken_optional_stream_never_retires_the_review(captured):
    p = captured
    result = p.call(dict(kind="substeps", steps=[1951], camera="cam_high"))
    assert result["evidence"]["error"]["code"] == "substeps_not_recorded"
    p.archive.write_bytes(b"broken archive")
    result = p.call(query())
    assert result["evidence"]["error"]["code"] == "substep_archive_unavailable"
    assert not (p.folder / "delivery_incomplete.json").exists()
    assert not (p.folder / "staged.json").exists()


def test_actual_pixel_capacity_does_not_automatically_sample(captured, monkeypatch):
    from event_trigger.launcher import history_access

    p = captured
    monkeypatch.setattr(history_access, "MAX_PIXELS", 10)
    result = p.call(query())
    assert result["evidence"]["error"]["code"] == "response_too_large"
    assert result["evidence"]["error"]["estimated_pixels"] > 10
    assert result["view_images"] == []


def test_other_episode_and_changed_pixels_cannot_become_evidence(captured):
    p = captured
    with zipfile.ZipFile(p.archive) as archive:
        data = {name: archive.read(name) for name in archive.namelist()}
    index = json.loads(data["index.json"])
    index["episode_id"] = "different-episode"
    data["index.json"] = json.dumps(index).encode()
    with zipfile.ZipFile(p.archive, "w") as archive:
        for name, value in data.items():
            archive.writestr(name, value)
    result = p.call(query())
    assert result["evidence"]["error"]["code"] == "invalid_substep_archive"
    assert result["view_images"] == []


def test_substep_reuse_requires_actual_transport_and_respects_context_and_crop(
    transport,
):
    from event_trigger.launcher import bounded_delivery as wire

    p = transport
    recorder = ArchiveFixture(
        p.root / "episode/rollout",
        "this-episode",
        lambda: 1952,
        0.004,
        lambda: {camera: np.zeros((10, 12, 3), np.uint8) for camera in CAMERAS},
    )
    for physical in range(1001, 1005):
        recorder.tick(physical)
    recorder.finish_ack()
    _, first, _ = supplement(p, query())
    assert len(first["complete_packet"]["view_images"]) == 1
    _, unproved, _ = supplement(p, query())
    assert (
        unproved["complete_packet"]["view_images"]
        == first["complete_packet"]["view_images"]
    )
    public_receipt(p, first["complete_packet"], first["complete_packet"]["view_images"])
    wire.verify(p.root, p.event["event_id"], p.prepared)
    _, reused, _ = supplement(p, query())
    assert reused["complete_packet"]["evidence"]["status"] == "reuse"
    assert reused["complete_packet"]["view_images"] == []
    assert reused["complete_packet"]["data"]["selections"][0]["actual_frames"]
    cropped = p.call(query(crop=[0, 0, 6, 8], scale=2))
    assert len(cropped["view_images"]) == 1
    from event_trigger.launcher.path_presentation import expand

    cache = (
        Path(
            expand(first["complete_packet"])["evidence"]["recipient_evidence_directory"]
        )
        / "context/image_receipts.json"
    )
    saved = json.loads(cache.read_text())
    saved["generation"] = "different-context"
    cache.write_text(json.dumps(saved))
    assert len(p.call(query())["view_images"]) == 1
    assert not (p.folder / "staged.json").exists()
