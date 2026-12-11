"""Small measured own-finger reference; no camera or object state."""

from functools import lru_cache
import importlib.util
import json


@lru_cache(maxsize=1)
def _resources():
    from event_trigger.paths import SKILL_ROOT

    root = SKILL_ROOT / "context"
    spec = importlib.util.spec_from_file_location(
        "hybrid_own_grasp_geometry", root / "grasp_geometry.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, json.loads((root / "robot_tool_reference.json").read_text())


def attach(packet):
    """Expose the contact reference at an existing grasp/direct review only."""
    scope = packet.get("mixed_control") or {}
    if (
        packet.get("owner") != "gpt"
        and "acquire" not in scope.get("goals", {}).values()
    ):
        return
    arms = (packet.get("robot_tool_geometry") or {}).get("arms", {})
    measured = packet.get("measured_finger_joints_m") or {}
    for arm, data in arms.items():
        joints = measured.get(arm, data.get("measured_finger_joints_m"))
        if joints is None:
            continue
        module, reference = _resources()
        value = module.finger_reference(
            reference, joints, arm, packet["current_eef"][arm]
        )
        a, b = [p["center_native_eef_m"] for p in value["patches"]]
        # current_eef survives both the compact camera view and Direct's
        # whitelist. The detailed body-geometry record intentionally does not.
        packet["current_eef"][arm]["distal_flat_contact_reference"] = dict(
            midpoint_world_m=[round(v, 6) for v in value["midpoint_world_m"]],
            inner_gap_m=round(abs(a[1] - b[1]), 6),
        )
