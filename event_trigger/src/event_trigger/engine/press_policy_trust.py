"""Accept an aligned policy successor while recording an unverified physical effect."""

MODE = "accept_policy_transition"
MARKERS = dict(completion_basis="policy_trusted", effect_status="unverified")


def is_trusted(evidence):
    """Classify a recorded receipt, not authorize a transaction."""
    return all((evidence or {}).get(key) == value for key, value in MARKERS.items())


def eligible(packet):
    if (
        packet.get("owner") != "system0"
        or packet.get("rollout_finished")
        or packet.get("task_completion_review")
        or packet.get("successor_after_completion")
        or "accept_transition" not in packet.get("allowed_decisions", ())
    ):
        return False
    scope = packet.get("mixed_control") or {}
    if not scope:
        pending = packet.get("pending_transition") or {}
        active = packet.get("system05") or {}
        return (
            packet.get("step_id", 0) > 0
            and bool(pending.get("proposal_id"))
            and bool(pending.get("candidate_subtask"))
            and bool(active.get("instance_id"))
            and pending.get("from_subtask") == active.get("current_subtask")
            and pending.get("from_committed_idx") == active.get("committed_idx")
            and not (packet.get("press_review") or {}).get("low_point")
        )
    goals = scope.get("goals") or {}
    # A preparation cue can name another arm. Actual reviewed attempts, not
    # those inferred cue flags, establish the required physical phase.
    stroke = scope.get("press_stroke") or {}
    if stroke.get("reference") == "operator_authorized_policy_load" and (
        (packet.get("press_execution_profile") or {}).get("execution")
        != "event_driven_policy"
    ):
        return False
    states = (packet.get("press_review") or {}).get("states") or {}
    acks, travel = stroke.get("acks", []), stroke.get("eef_down_up_mm", [])
    retreated = (
        bool(states)
        and set(states.values()) == {"unloaded"}
        and stroke.get("reference")
        in ("reviewed_load", "operator_authorized_policy_load")
        and stroke.get("arm") in states
        and len(acks) == 3
        and all(type(x) is int for x in acks)
        and scope.get("entry_step_id", 0)
        <= acks[0]
        < acks[1]
        < acks[2]
        <= packet["step_id"]
        and len(travel) == 2
        and all(type(x) in (float, int) and x >= 0.1 for x in travel)
    )
    return (
        packet.get("owner") == "system0"
        and not packet.get("rollout_finished")
        and "accept_transition" in packet.get("allowed_decisions", [])
        and bool(goals)
        and set(goals.values()) == {"press"}
        and retreated
    )


def validate(session, response):
    from .press_intent import receipt_candidates
    from event_trigger.policy_agent.robodojo.robodojo_server.gate_assessment import (
        validate_assessment,
    )
    from event_trigger.policy_agent.robodojo.robodojo_server.validation import (
        validate_public_language,
    )

    if response.get("mode") != MODE or not eligible(session.packet):
        raise ValueError(
            "Policy trust requires an eligible System0 stage and active nonterminal successor"
        )
    scope = session._mixed_grasp_scope()
    if (
        bool(scope) != bool(session.packet.get("mixed_control"))
        or (scope and set(scope["goals"].values()) != {"press"})
        or session.owner != "system0"
    ):
        raise ValueError(
            "Policy trust cannot close acquisition, release or exclusive recovery"
        )
    if response.get("request_id") != session.request_id:
        raise ValueError("Policy trust requires the current request")
    if any(
        key in response
        for key in (
            "press_actuation_steps",
            "acquired_arms",
            "release_outcomes",
            "interaction_outcome",
            "steps",
            "target",
            "edit",
        )
    ):
        raise ValueError(
            "Unverified semantic acceptance claims no physical outcome or motion"
        )
    prior = getattr(session, "_policy_trust_cycles", None)
    if (
        not prior
        or prior["request_id"] != response["request_id"]
        or prior["goal"] != session._operation_goal()
    ):
        raise ValueError("Policy trust requires the current occurrence receipt binding")
    if scope:
        cycles = prior["cycles"]
        step = int(session.task.take_action_cnt)
        candidates = receipt_candidates(
            session._experience,
            scope["entry_step_id"],
            step,
            prior.get("loading_directions", {}),
        )
        if not cycles or any(
            type(c.get("end")) is not int
            or not scope["entry_step_id"] <= c["start"] < c["low"] < c["end"] <= step
            or c["low"] not in candidates.get(arm, set())
            for arm, c in cycles.items()
        ):
            raise ValueError(
                "Policy trust requires actual recorded descent and retreat for every reviewed press arm"
            )
    validate_assessment(response, dict(step_id=int(session.task.take_action_cnt)))
    validate_public_language(response)
    assessment = response["assessment"]
    if (
        assessment["execution_status"] != "uncertain"
        or assessment["intent_status"] != "aligned"
    ):
        raise ValueError(
            "Policy trust requires uncertain effect and aligned successor, not observed failure"
        )
    evidence = response.get("evidence") or {}
    session._check_evidence(evidence)
    if not is_trusted(evidence) or any(
        key in evidence
        for key in ("entire_subtask_complete", "entire_task_complete", "requirements")
    ):
        raise ValueError(
            "Policy trust must explicitly retain unverified effect without completion claims"
        )
    return (set(), [], set(), {}) if scope else None


def authorizes_acceptance(session, request_id, evidence, terminal):
    response = getattr(session, "_policy_trust_response", None)
    if response is None:
        return False
    if (
        terminal
        or response["request_id"] != request_id
        or response["evidence"] != evidence
    ):
        raise ValueError(
            "Policy trust cannot authorize a different or terminal transaction"
        )
    validate(session, response)
    return True


def authorizes_commit(session, request_id, evidence, next_text, completed):
    """Only the already validated, exactly bound provider transaction may advance."""
    response = getattr(session, "_policy_trust_response", None)
    binding = getattr(session, "_accepting_transition", None)
    return bool(
        response
        and binding
        and response["request_id"] == request_id
        and response["evidence"] == evidence
        and is_trusted(evidence)
        and binding["record"]["evidence"] == evidence
        and binding["proposal"]["candidate_subtask"] == next_text
        and binding["record"]["completed_subtasks"] == completed
    )
