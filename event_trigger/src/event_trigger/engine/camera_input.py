CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def observation(packet):
    if packet.get("rollout_finished"):
        return packet
    result = dict(packet)
    current = {
        item["camera"]: item
        for item in packet["images"]
        if not item.get("source_camera")
    }
    if set(current) != set(CAMERAS):
        raise ValueError("Expected exactly the three current RGB cameras")
    order = CAMERAS
    result["images"] = [current[camera] for camera in order]
    result.pop("recent_actual_motion", None)
    result.pop("robot_tool_geometry", None)
    if result.get("system0_proposal") is not None:
        proposal = dict(result["system0_proposal"])
        proposal.pop("tool_body_geometry", None)
        proposal["eef_trajectory"] = [
            dict(
                row,
                **{
                    arm: {
                        key: value
                        for (key, value) in row[arm].items()
                        if key != "joint_interpolation_midpoint"
                    }
                    for arm in ("left", "right")
                },
            )
            for row in proposal["eef_trajectory"]
        ]
        result["system0_proposal"] = proposal
    return result
