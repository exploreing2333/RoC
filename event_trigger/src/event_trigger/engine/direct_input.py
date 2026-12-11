from copy import deepcopy


def direct_packet(packet):
    if (
        packet.get("owner") != "gpt"
        or packet.get("successor_after_completion") is not None
    ):
        return packet
    names = (
        "protocol",
        "episode_id",
        "task",
        "instruction",
        "request_id",
        "step_id",
        "current_state",
        "current_eef",
        "allowed_decisions",
        "failure_contract",
        "finish_routing",
        "repair_layer",
        "owner",
        "control_phase",
        "semantic_version",
        "memory_version",
        "max_episode_steps",
        "remaining_steps",
        "eef_execution_limit",
        "observation_path",
        "history_path",
        "notes_path",
        "rollout_finished",
        "next_call",
        "images",
        "episode_experience",
        "previous_result",
        "new_execution_segments",
        "eef_control_feedback",
        "takeover",
        "initial_joint_handoff",
    )
    result = {name: deepcopy(packet[name]) for name in names if name in packet}
    # The read-only detail/substep interface binds this published request to
    # its full record in either ownership mode. Keep the link, not its body.
    if packet.get("unexecuted_continuation"):
        result["unexecuted_continuation"] = deepcopy(packet["unexecuted_continuation"])
    if "full_observation_path" in packet:
        result["full_observation_path"] = packet["full_observation_path"]
    if "measured_finger_joints_m" in packet:
        result["measured_finger_joints_m"] = deepcopy(
            packet["measured_finger_joints_m"]
        )
    if "press_review" in packet:
        result["press_review"] = deepcopy(packet["press_review"])
    if packet.get("task_completion_review") is not None:
        result["task_completion_review"] = deepcopy(packet["task_completion_review"])
    elif any(
        mode in packet["allowed_decisions"]
        for mode in ("accept_transition", "verify_completion")
    ):
        result["pending_transition"] = deepcopy(packet["pending_transition"])
    result["same_episode_history"] = dict(
        policy_history_path=result.get("history_path"),
        rgb_action_eef_manifest_path=(result.get("episode_experience") or {}).get(
            "manifest_path"
        ),
        instruction="Use the persistent conversation first; open relevant earlier RGB/action/EEF records by path only when useful.",
    )
    result["system05"] = {
        name: deepcopy(packet["system05"][name])
        for name in (
            "current_subtask",
            "approved_completed_subtasks",
            "instance_id",
            "committed_idx",
        )
        if name in packet["system05"]
    }
    return result


def pose_specs(specs):
    result = deepcopy(specs)
    for tool in result:
        if tool["name"] != "robodojo_act":
            continue
        response = tool["inputSchema"]["properties"]["response"]
        response["properties"].pop("gripper_commands", None)
        for pose in response["properties"]["target"]["properties"].values():
            pose["properties"]["gripper_closed"] = {"type": "boolean"}
            if "gripper_closed" not in pose["required"]:
                pose["required"].append("gripper_closed")
        if "transport_waypoints" in response["properties"]:
            response["properties"]["transport_waypoints"]["items"] = deepcopy(
                response["properties"]["target"]
            )
    return result


def native_response(response):
    """Convert boolean gripper commands to actuator commands without changing targets or decisions."""
    if not response or response.get("mode") != "eef":
        return response
    result = deepcopy(response)
    commands = {}
    for arm in ("left", "right"):
        pose = result["target"][arm]
        closed = pose.pop("gripper_closed")
        if type(closed) is not bool:
            raise ValueError("Direct gripper_closed must be boolean")
        commands[arm] = "close" if closed else "open"
    result["gripper_commands"] = commands
    return result
