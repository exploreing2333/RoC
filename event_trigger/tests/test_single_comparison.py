"""The actual single-actor tool recovers transients and survives direct ownership."""

import json
from pathlib import Path
import pytest
from event_trigger.engine.direct_input import direct_packet
from event_trigger.policy_agent.robodojo.skill.evidence_tool import collect
from synthetic_substeps import ArchiveFixture, CAMERAS
from test_single_evidence_streams import recorded
from test_observation_comparison import pixels
from test_rgb_edge import POINTS


def setup(recorded, shifts=(0, 0.9, 0)):
    f, output, tmp = recorded
    (output / "substep_rgb/ack_000004.zip").unlink()
    frames = iter(shifts)

    def capture():
        value = pixels(next(frames))
        return {c: value for c in CAMERAS}

    recorder = ArchiveFixture(output, "one", lambda: 4, 0.004, capture)
    for t in range(38, 38 + len(shifts)):
        recorder.tick(t)
    recorder.finish_ack()
    f.packet.update(owner="gpt", allowed_decisions=["eef"], step_id=6)
    # A direct projection must retain the same published full-record binding.
    packet = direct_packet(f.packet)
    assert packet["full_observation_path"] == f.packet["full_observation_path"]
    Path(packet["full_observation_path"]).write_text(json.dumps(packet))
    return f, output, tmp, packet


def read(value, **options):
    f, output, tmp, packet = value
    selection = dict(
        steps=[4],
        camera="cam_high",
        stream="substeps",
        compare=dict(reference=dict(ack=4), points=POINTS),
        **options,
    )
    reply, paths = collect(
        dict(selections=[selection]),
        f.rows,
        step=6,
        directory=tmp / "scratch",
        context=(output, packet),
    )
    return json.loads(reply["contentItems"][0]["text"])["records"][0], paths


def test_transient_with_equal_endpoints_is_in_same_tool_response(recorded):
    data, paths = read(setup(recorded))
    assert data["summary"]["selected"] == data["summary"]["measured"] == 3
    assert data["summary"]["maximum"]["physics_step"] == 39
    assert data["summary"]["maximum"]["displacement_px"] == pytest.approx(0.9, abs=0.1)
    assert data["summary"]["last"]["displacement_px"] == pytest.approx(0, abs=0.1)
    assert len(paths) == 1 and 39 in [
        r["physics_step"] for r in data["representative_frames"]
    ]
    assert len(json.loads(Path(data["full_record_path"]).read_text())["samples"]) == 3
    assert "samples" not in data and "success" not in data


def test_large_interval_is_summarized_without_discarding_measurements(recorded):
    value = setup(recorded, (0,) * 50 + (0.9,) + (0,) * 50)
    data, paths = read(value)
    assert data["summary"]["selected"] == 101 and len(paths) == 1
    assert len(json.loads(Path(data["full_record_path"]).read_text())["samples"]) == 101
    assert "samples" not in data
    # Raw access remains unrestricted and contains every selected actual tick.
    f, output, tmp, packet = value
    raw, _ = collect(
        dict(selections=[dict(steps=[4], camera="cam_high", stream="substeps")]),
        f.rows,
        step=6,
        directory=tmp / "raw",
        context=(output, packet),
    )
    d = json.loads(raw["contentItems"][0]["text"])["records"][0]
    assert len(d["selections"][0]["actual_frames"]) == 101


def test_unchanged_and_invalid_regions_remain_distinct(recorded):
    value = setup(recorded, (0, 0, 0))
    data, paths = read(value, images=False)
    assert data["summary"]["maximum"]["displacement_px"] == pytest.approx(0, abs=0.1)
    assert paths == []
    f, output, tmp, packet = value
    raw, _ = collect(
        dict(
            selections=[
                dict(
                    steps=[4],
                    camera="cam_high",
                    stream="substeps",
                    compare=dict(reference=dict(ack=4), points=[0.1, 0.1, 0.1, 0.2]),
                    images=False,
                )
            ]
        ),
        f.rows,
        step=6,
        directory=tmp / "invalid",
        context=(output, packet),
    )
    d = json.loads(raw["contentItems"][0]["text"])["records"][0]
    assert d["summary"]["measured"] == 0 and d["measurement_status"] == "unavailable"


def test_motion_and_all_rgb_measurements_share_one_read(recorded):
    data, paths = read(setup(recorded), fields=["after_step_id", "after_eef"])
    assert len(data["acknowledged_operations"]) == 1
    assert data["acknowledged_operations"][0]["after_step_id"] == 4
    assert data["summary"]["selected"] == 3 and paths


def test_direct_binding_still_rejects_other_request_and_future_tick(recorded):
    value = setup(recorded)
    value[3]["request_id"] = "different"
    with pytest.raises(ValueError, match="identity"):
        read(value)
    value[3]["request_id"] = "current"
    with pytest.raises(ValueError, match="recorded"):
        read(value, ticks=[999])


def test_detail_extrema_use_ack_identity_despite_capture_tick_metadata(recorded):
    import hashlib
    from PIL import Image

    f, output, tmp = recorded
    for ack, shift in [(4, 0.0), (5, 0.9)]:
        folder = output / f"actor_rgb/ack_{ack:06d}"
        path = folder / "cam_high.png"
        rgb = pixels(shift)
        Image.fromarray(rgb).save(path)
        index = json.loads((folder / "index.json").read_text())
        im = next(i for i in index["cameras"] if i["camera"] == "cam_high")
        im.update(
            width=rgb.shape[1],
            height=rgb.shape[0],
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        (folder / "index.json").write_text(json.dumps(index))
    reply, paths = collect(
        dict(
            selections=[
                dict(
                    steps=[4, 5],
                    camera="cam_high",
                    stream="detail",
                    images=True,
                    compare=dict(reference=dict(ack=4), points=POINTS),
                )
            ]
        ),
        f.rows,
        step=6,
        directory=tmp / "detail_compare",
        context=(output, f.packet),
    )
    data = json.loads(reply["contentItems"][0]["text"])["records"][0]
    assert len(paths) == 1
    assert data["summary"]["maximum"]["displacement_px"] == pytest.approx(0.9, abs=0.1)
    assert data["representative_frames"] == [
        dict(ack=4, physics_step=None),
        dict(ack=5, physics_step=None),
    ]
    assert data["summary"]["maximum"]["physics_step"] == 50


def test_explicit_reference_outside_range_is_read_in_same_comparison(recorded):
    f, output, tmp = recorded
    reply, paths = collect(
        dict(
            selections=[
                dict(
                    steps=[5],
                    camera="cam_high",
                    stream="detail",
                    images=False,
                    compare=dict(reference=dict(ack=4), points=POINTS),
                )
            ]
        ),
        f.rows,
        step=6,
        directory=tmp / "reference_compare",
        context=(output, f.packet),
    )
    data = json.loads(reply["contentItems"][0]["text"])["records"][0]
    full = json.loads(Path(data["full_record_path"]).read_text())
    assert data["reference_added_to_comparison"] is True
    assert data["selected_ack_range"] == [5, 5]
    assert [r["source"]["ack"] for r in full["samples"]] == [4, 5]
    assert paths == []


@pytest.mark.parametrize("reference", [0, 7])
def test_auto_included_reference_still_requires_recorded_past_ack(recorded, reference):
    f, output, tmp = recorded
    with pytest.raises(ValueError):
        collect(
            dict(
                selections=[
                    dict(
                        steps=[5],
                        camera="cam_high",
                        stream="detail",
                        compare=dict(reference=dict(ack=reference), points=POINTS),
                    )
                ]
            ),
            f.rows,
            step=6,
            directory=tmp / "bad_reference",
            context=(output, f.packet),
        )
