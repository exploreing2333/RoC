"""Only local supported correspondences may produce a pixel measurement."""

import numpy as np
import pytest
from event_trigger.policy_agent.robodojo.skill.grasp_comparison import measure


def scene(offset=0, *, duplicate=False, hidden=False):
    image = np.full((160, 200, 3), 40, dtype=np.uint8)
    patch = np.random.default_rng(42).integers(0, 255, (20, 20, 3), dtype=np.uint8)
    if not hidden:
        image[60:80, 60 + offset : 80 + offset] = patch
    if duplicate:
        image[:] = 40
        image[60:80, 50:70] = patch
        image[60:80, 75:95] = patch
    return image


def pose(angle=0):
    return dict(
        position=[0, 0, 1], quaternion_wxyz=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    )


def compare(frames, poses=None):
    return measure(
        frames,
        poses or [pose() for _ in frames],
        target_region=[0.3, 0.375, 0.4, 0.5],
        closing_point=[0.5, 0.4375],
    )


def test_measured_pixel_change_has_no_contact_success_or_world_target():
    result = compare([scene(), scene(10)])
    assert result[0]["offset_px"] == [-30.0, 0.0]
    assert result[1]["offset_px"] == [-20.0, 0.0]
    assert result[1]["distance_px"] == 20
    assert not {"success", "contact", "world_target"} & set(result[1])


@pytest.mark.parametrize("frame", [scene(hidden=True), scene(duplicate=True)])
def test_occlusion_or_ambiguous_match_is_unknown_and_never_silently_reacquired(frame):
    result = compare([scene(), frame, scene()])
    assert result[1]["status"] == result[2]["status"] == "unknown"


def test_pose_change_invalidates_local_locus():
    result = compare([scene(), scene()], [pose(), pose(0.2)])
    assert result[1]["status"] == "unknown"


def test_uniform_patch_does_not_fabricate_tracking():
    assert all(
        r["status"] == "unknown"
        for r in compare([np.zeros((160, 200, 3), np.uint8)] * 2)
    )


def test_no_invented_depth_for_unchanged_images_with_real_motion():
    poses = [pose(), pose()]
    poses[1]["position"][2] += 0.01
    result = compare([scene(), scene()], poses)
    assert result[1]["offset_px"] == result[0]["offset_px"]
    assert result[1]["eef_delta_m"] == [0, 0, 0.01]


from test_single_evidence_streams import recorded, run


def test_actual_tool_returns_compact_measurement_without_extra_rgb(recorded):
    f, output, _ = recorded
    from PIL import Image

    for row in f.rows:
        row["after_eef"] = {"right": pose()}
        image = next(
            im for im in row["after_images"] if im["camera"] == "cam_right_wrist"
        )
        Image.fromarray(scene(row["after_step_id"] - 2)).save(image["path"])
    data, paths = run(
        recorded,
        dict(
            steps=[2, 3, 4],
            camera="cam_right_wrist",
            grasp_compare=dict(
                reference_ack=2,
                target_region=[0.3, 0.375, 0.4, 0.5],
                closing_point=[0.5, 0.4375],
            ),
        ),
    )
    record = data["records"][0]
    assert record["last"]["status"] == "measured" and record["distance_change_px"] == -2
    assert paths == [] and data["image_paths"] == []
    import json
    from pathlib import Path

    full = json.loads(Path(record["record_path"]).read_text())
    assert [s["ack"] for s in full["samples"]] == [2, 3, 4]
    assert len(json.dumps(record)) < 1100


def test_grasp_measurement_cannot_read_future_ack_or_head_camera(recorded):
    selection = dict(
        steps=[7],
        camera="cam_right_wrist",
        grasp_compare=dict(
            reference_ack=7,
            target_region=[0.3, 0.375, 0.4, 0.5],
            closing_point=[0.5, 0.4375],
        ),
    )
    with pytest.raises(ValueError, match="current actual ACK"):
        run(recorded, selection)
    selection.update(steps=[2], camera="cam_high")
    selection["grasp_compare"]["reference_ack"] = 2
    with pytest.raises(ValueError, match="wrist RGB"):
        run(recorded, selection)
