"""Own-tool geometry stays distinct from object contact and native execution."""

import importlib.util
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

from event_trigger.paths import SKILL_ROOT
from event_trigger.engine.policy_context import prepare


def load(path):
    spec = importlib.util.spec_from_file_location("grasp_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = load(SKILL_ROOT / "context/grasp_geometry.py")


@pytest.mark.parametrize("q", [[1, 0, 0, 0], [0.5] * 4, [0, 1, 0, 0]])
def test_selected_tool_point_round_trip_and_rotation_preservation(q):
    eef = dict(position=[0.14, -0.21, 0.93], quaternion_wxyz=[1, 0, 0, 0])
    local = [0.148, 0.017, -0.004]
    old = deepcopy(eef)
    world = G.anchor_world(eef, local)
    target = G.reorient_about_anchor(eef, q, local)
    assert G.anchor_world(target, local) == pytest.approx(world, abs=1e-12)
    assert target == G.native_target(world, q, local)
    assert eef == old
    # Not a second TCP bias, and not a mandated 12cm or distal-patch anchor.
    assert G.native_target(world, [1, 0, 0, 0], local)["position"] == pytest.approx(
        eef["position"]
    )


def test_actual_finger_travel_and_mirrored_surfaces_do_not_infer_capture():
    ref = json.loads((SKILL_ROOT / "context/robot_tool_reference.json").read_text())
    original = deepcopy(ref)
    eef = dict(position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0])
    for arm, prefix in [("left", "fl"), ("right", "fr")]:
        opened = G.finger_reference(
            ref, {prefix + "_joint7": 0.045, prefix + "_joint8": 0.045}, arm, eef
        )
        asymmetric = G.finger_reference(
            ref, {prefix + "_joint7": 0.034, prefix + "_joint8": 0.032}, arm, eef
        )
        a, b = [p["center_native_eef_m"] for p in opened["patches"]]
        c, d = [p["center_native_eef_m"] for p in asymmetric["patches"]]
        assert c[1] - a[1] == pytest.approx(-0.011)
        assert d[1] - b[1] == pytest.approx(0.013)
        assert asymmetric["midpoint_native_eef_m"][1] - opened["midpoint_native_eef_m"][
            1
        ] == pytest.approx(0.001)
        assert "success" not in asymmetric and "contact" not in asymmetric
    assert ref == original


@pytest.mark.parametrize(
    "q", [[0, 0, 0, 0], [2, 0, 0, 0], [1, 0, 0, float("nan")], [True, 0, 0, 0]]
)
def test_invalid_orientation_is_not_silently_reinterpreted(q):
    with pytest.raises(ValueError):
        G.native_target([0, 0, 0], q, [0.12, 0, 0])


def test_missing_measured_fingers_do_not_fall_back_to_commanded_opening():
    ref = json.loads((SKILL_ROOT / "context/robot_tool_reference.json").read_text())
    with pytest.raises(KeyError):
        G.finger_reference(
            ref, {}, "right", dict(position=[0] * 3, quaternion_wxyz=[1, 0, 0, 0])
        )


def test_helper_is_copied_into_isolated_actor_context(tmp_path):
    context = tmp_path / "context"
    context.mkdir()
    (context / "eef_control.md").write_text("native frame contract\n")
    receipts = prepare(SKILL_ROOT / "SKILL.md", tmp_path)
    helper = context / "grasp_geometry.py"
    assert (
        helper.read_bytes() == (SKILL_ROOT / "context/grasp_geometry.py").read_bytes()
    )
    assert any(r["file"] == "grasp_geometry.py" for r in receipts)
    isolated = load(helper)
    assert isolated.native_target([0, 0, 0], [1, 0, 0, 0], [0.12, 0, 0])[
        "position"
    ] == [-0.12, 0, 0]
