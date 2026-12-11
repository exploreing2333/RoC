from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation


def own_motion(before, after):
    """Measured or candidate own-reference motion; no camera/object state."""

    def rotation(p):
        q = np.asarray(p["quaternion_wxyz"], float)
        return Rotation.from_quat(q[[1, 2, 3, 0]])

    (r0, r1) = (rotation(before), rotation(after))
    (p0, p1) = (np.asarray(before["position"]), np.asarray(after["position"]))
    d = p1 - p0
    offset = np.array([0.12, 0, 0])
    angular = (r1 * r0.inv()).as_rotvec()
    return dict(
        native_eef_delta_world_m=d.tolist(),
        native_eef_delta_in_start_tool_axes_m=r0.inv().apply(d).tolist(),
        nominal_center_delta_world_m=(
            p1 + r1.apply(offset) - p0 - r0.apply(offset)
        ).tolist(),
        rotation_delta_world_rotvec_rad=angular.tolist(),
        rotation_magnitude_rad=float(np.linalg.norm(angular)),
        interpretation="Own-reference movement only. Native +x is tool forward; nominal center is NOT a target/contact coordinate.",
    )


def candidate_motion_table(rows, current_eef):
    """The full actual candidate in compact own-motion units; no object truth."""
    result = []
    for index, row in enumerate(rows):
        arms = {}
        for arm in ("left", "right"):
            target = row[arm]
            motion = own_motion(current_eef[arm], target)
            arms[arm] = [
                *[round(1000 * x, 3) for x in motion["native_eef_delta_world_m"]],
                *[round(1000 * x, 3) for x in motion["nominal_center_delta_world_m"]],
                *[
                    round(180 / np.pi * x, 3)
                    for x in motion["rotation_delta_world_rotvec_rad"]
                ],
                round(float(target["gripper_opening_command"]), 6),
            ]
        result.append(
            dict(action=index + 1, queue_index=row.get("queue_index", index), arms=arms)
        )
    return result
