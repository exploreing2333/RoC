from copy import deepcopy


def fields(value, names):
    return {k: deepcopy(value[k]) for k in names if k in (value or {})}


def compact_eef_feedback(feedback):
    if not feedback:
        return None
    result = fields(
        feedback,
        (
            "source",
            "request_id",
            "start_step",
            "end_step",
            "requested_steps",
            "executed_steps",
        ),
    )
    attempt = feedback["last_attempt"]
    result["target_error"] = deepcopy(attempt["target_error"])
    result["ik"] = {
        arm: fields(
            data,
            (
                "accepted",
                "status",
                "uniform_scale",
                "initial_uniform_scale",
                "backtrack_scale",
                "backtracks",
                "collision_rejections",
                "pose_descent_rejections",
            ),
        )
        for (arm, data) in attempt.get("ik_diagnostics", {}).items()
    }
    result["ik_status"] = fields(
        attempt.get("ik_controller_status"),
        ("accepted", "status", "robot_self_collision_pairs"),
    )
    execution = attempt.get("execution_status")
    result["execution"] = (
        fields(
            execution,
            (
                "executed",
                "status",
                "tracking_ok",
                "halt_at_measured_state",
                "synchronized_duration_s",
                "arms",
                "loading_endpoint_reached",
            ),
        )
        if execution is not None
        else None
    )
    if result["execution"] is not None:
        result["execution"]["tracking_scope"] = "bounded_joint_command"
    if feedback.get("steps_are_maximum_budget"):
        result["steps_are_maximum_budget"] = True
        result["waypoint"] = fields(
            feedback.get("waypoint"),
            (
                "reached",
                "position_tolerance_m",
                "rotation_tolerance_rad",
                "task_success_inferred",
            ),
        )
    if "transport_execution" in feedback:
        result["transport_execution"] = deepcopy(feedback["transport_execution"])
    if "endpoint_release" in feedback:
        result["endpoint_release"] = deepcopy(feedback["endpoint_release"])
    return result


def compact_proposal(proposal):
    if proposal is None:
        return None
    result = fields(
        proposal,
        (
            "proposal_id",
            "proposal_path",
            "action_sha256",
            "source_native_step",
            "remaining_actions",
            "execution_limit",
            "frame",
            "link",
            "injected_condition",
            "actions_qpos",
            "tool_body_geometry",
        ),
    )
    result["eef_trajectory"] = [
        dict(
            queue_index=row["queue_index"],
            **{
                arm: fields(
                    row[arm],
                    (
                        "position",
                        "quaternion_wxyz",
                        "nominal_gripper_center",
                        "jaw_closing_axis_world",
                        "joint_interpolation_midpoint",
                        "gripper_opening_command",
                    ),
                )
                for arm in ("left", "right")
            },
        )
        for row in proposal["eef_trajectory"]
    ]
    return result


def compact_segment(record, transitions):
    result = fields(
        record,
        (
            "decision",
            "start_tick",
            "end_tick",
            "source",
            "source_detail",
            "executed_steps",
            "execution_path",
            "terminal",
        ),
    )
    result["response"] = fields(
        record.get("response"),
        (
            "mode",
            "reason",
            "steps",
            "target",
            "gripper_commands",
            "edit",
            "until_target",
            "transport_waypoints",
            "release_at_target",
        ),
    )
    result["simulation_duration_s"] = sum(
        (e["simulation_duration_s"] for e in transitions)
    )
    if transitions:
        result["before_eef"] = deepcopy(transitions[0]["before_eef"])
        result["after_eef"] = deepcopy(transitions[-1]["after_eef"])
    return result


def actor_observation(
    packet, *, policy_history, transitions, delivered_segments, full_observation_path
):
    """Return three current images and causal segment feedback, like direct.

    Full per-ACK RGB/actions/EEF/IK remain accessible through the linked files.
    delivered_segments is an episode-local cursor, independent of ownership.
    """
    result = fields(
        packet,
        (
            "protocol",
            "episode_id",
            "task",
            "instruction",
            "request_id",
            "step_id",
            "current_state",
            "current_eef",
            "system05",
            "allowed_decisions",
            "failure_contract",
            "finish_routing",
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
        ),
    )
    result["images"] = [
        deepcopy(item) for item in packet["images"] if not item.get("source_camera")
    ]
    result["full_observation_path"] = str(full_observation_path)
    if packet.get("unexecuted_continuation"):
        result["unexecuted_continuation"] = deepcopy(packet["unexecuted_continuation"])
    if packet.get("recovery_context"):
        result["recovery_context"] = deepcopy(packet["recovery_context"])
    if packet.get("initial_goal_review"):
        result["initial_goal_review"] = True
    experience = packet["episode_experience"]
    result["episode_experience"] = fields(
        experience, ("manifest_path", "policy_history_path", "transition_count")
    )
    result["supervisor_history_path"] = packet["supervisor_history_path"]
    if packet.get("operation_review"):
        result["operation_review"] = deepcopy(packet["operation_review"])
    if "press_review" in packet:
        result["press_review"] = deepcopy(packet["press_review"])
    if "press_execution_profile" in packet:
        result["press_execution_profile"] = deepcopy(packet["press_execution_profile"])
    if packet.get("interaction_control_mode"):
        result["interaction_control_mode"] = packet["interaction_control_mode"]
    if packet.get("mixed_control"):
        result["mixed_control"] = deepcopy(packet["mixed_control"])
        # The source record retains raw RGB measurements. Their significance
        # is not a contact/success verdict and must not bias the actor as one.
        result["mixed_control"].pop("target_edge", None)
        if result["mixed_control"].get("press_stroke"):
            result["mixed_control"].pop("press_motion", None)
        if packet.get("measured_finger_joints_m"):
            result["measured_finger_joints_m"] = deepcopy(
                packet["measured_finger_joints_m"]
            )
    by_step = {e["after_step_id"]: e for e in transitions}

    def segment(record):
        actual = [
            by_step[i] for i in range(record["start_tick"] + 1, record["end_tick"] + 1)
        ]
        return compact_segment(record, actual)

    new = policy_history[delivered_segments:]
    result["previous_result"] = segment(policy_history[-1]) if policy_history else None
    if len(new) > 1:
        result["new_execution_segments"] = [segment(record) for record in new[:-1]]
    result["eef_control_feedback"] = compact_eef_feedback(
        packet.get("eef_control_feedback")
    )
    event = deepcopy(packet.get("supervisor_event"))
    if event:
        event.get("evidence", {}).pop("queued_grippers", None)
    result["supervisor_event"] = event
    proposal = packet.get("system0_proposal")
    if packet.get("owner") == "system0" and proposal is not None:
        result["system0_proposal"] = compact_proposal(proposal)
    if packet.get("pending_transition") is not None:
        result["pending_transition"] = deepcopy(packet["pending_transition"])
    if packet.get("task_completion_review") is not None:
        result["task_completion_review"] = fields(
            packet["task_completion_review"],
            ("status", "at_step", "native_success_required", "record_path"),
        )
    takeover = packet.get("takeover")
    if takeover is not None:
        result["takeover"] = fields(
            takeover,
            (
                "takeover_id",
                "instance_id",
                "committed_idx",
                "completion_scope",
                "started_step",
            ),
        )
    if packet.get("owner") == "gpt":
        result["robot_tool_geometry"] = fields(
            packet.get("robot_tool_geometry"), ("arms",)
        )
        measured = {
            arm: deepcopy(data["measured_finger_joints_m"])
            for arm, data in (packet.get("robot_tool_geometry") or {})
            .get("arms", {})
            .items()
            if data.get("measured_finger_joints_m") is not None
        }
        if measured:
            result["measured_finger_joints_m"] = measured
        result["initial_joint_handoff"] = fields(
            packet.get("initial_joint_handoff"),
            ("current_joint_error_max_rad", "exact_return_verified"),
        )
        returned = (packet.get("initial_joint_handoff") or {}).get("last_return_status")
        if returned is not None:
            result["initial_joint_handoff"]["last_return_status"] = fields(
                returned,
                (
                    "attempted",
                    "verified",
                    "tolerance_rad",
                    "final_joint_error_max_rad",
                    "reason",
                    "status",
                ),
            )
        if packet.get("task_completion_review") is not None:
            result.pop("initial_joint_handoff", None)
    successor = packet.get("successor_after_completion")
    if successor is not None:
        result["successor_after_completion"] = fields(
            successor, ("completed", "at_step", "query_attempts")
        )
        result["successor_after_completion"]["proposal"] = fields(
            successor.get("proposal"),
            (
                "proposal_id",
                "from_committed_idx",
                "to_committed_idx",
                "from_subtask",
                "candidate_subtask",
                "memory_update",
                "parse_error",
                "parse_valid",
                "completed_input",
                "memory_version",
                "same_text_event_allowed",
            ),
        )
    return result
