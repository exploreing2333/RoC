"""Require outcome/intent evidence before editing a policy action proposal."""

COMPACT_FIELDS = (
    "current_subgoal",
    "execution_status",
    "execution_evidence",
    "intent_status",
    "intent_evidence",
)


def is_compact(value):
    return isinstance(value, dict) and set(value) == set(COMPACT_FIELDS)


def validate_assessment(response, request):
    assessment = response.get("assessment")
    if not isinstance(assessment, dict):
        raise ValueError("Outcome and intent assessment required")
    compact = is_compact(assessment)
    reviewed_loading = (
        response["mode"] == "eef"
        and request.get("reviewed_press_loading") is True
        and response.get("press_low_decision") == "deepen"
    )
    successor = response.get("after_press_successor")
    matched_successor = (
        reviewed_loading
        and isinstance(successor, dict)
        and bool(request.get("offered_press_successor_id"))
        and successor.get("proposal_id") == request["offered_press_successor_id"]
        and successor.get("other_requirements_satisfied") is True
    )
    if compact and (
        (response["mode"] not in ("approve", "keep_system0") and not reviewed_loading)
        or "interaction_outcome" in response
        or "after_press_successor" in response
        and not matched_successor
    ):
        raise ValueError(
            "Compact assessment cannot authorize correction or combined completion"
        )
    progress = assessment.get("task_progress")
    if not compact and not isinstance(progress, dict):
        raise ValueError("Generic task_progress required")
    for key in () if compact else ("verified_completed", "remaining"):
        if not isinstance(progress.get(key), list) or any(
            (not isinstance(item, str) or not item.strip() for item in progress[key])
        ):
            raise ValueError(f"task_progress.{key} must be a list of subgoal strings")
    if not compact and (
        not isinstance(progress.get("currently_attempting"), str)
        or not progress["currently_attempting"].strip()
    ):
        raise ValueError("task_progress.currently_attempting required")
    text_fields = (
        ("current_subgoal", "execution_evidence", "intent_evidence")
        if compact
        else (
            "current_subgoal",
            "execution_evidence",
            "expected_next_intent",
            "predicted_next_intent",
            "intent_evidence",
        )
    )
    for key in text_fields:
        if not isinstance(assessment.get(key), str) or not assessment[key].strip():
            raise ValueError(f"Assessment requires visible-evidence text: {key}")
    execution = assessment.get("execution_status")
    intent = assessment.get("intent_status")
    if execution not in (
        "not_started",
        "progressing",
        "failed",
        "uncertain",
        "recovered",
    ):
        raise ValueError("Unknown execution assessment status")
    if intent not in ("aligned", "misaligned", "uncertain"):
        raise ValueError("Unknown intent assessment status")
    if (request["step_id"] == 0) != (execution == "not_started"):
        raise ValueError("not_started is required only before the first control step")
    (failure, wrong_intent) = (execution == "failed", intent == "misaligned")
    if response["mode"] in ("edit", "eef"):
        if (
            request.get("reviewed_press_loading") is True
            and response.get("press_low_decision") == "deepen"
        ):
            return "reviewed_press_loading"
        if not (failure or wrong_intent):
            raise ValueError("Takeover requires observed failure or wrong task intent")
        return (
            "both"
            if failure and wrong_intent
            else "execution_failure"
            if failure
            else "wrong_intent"
        )
    return "none"


def previous_observation(request, record):
    """Only prior RGB/robot measurements and executed command history."""
    if request is None:
        return None
    return dict(
        step_id=request["step_id"],
        images=request["images"],
        current_eef=request["current_eef"],
        current_state=request["current_state"],
        executed_steps=record["executed_steps"],
        executed_gripper_closed=record["executed_gripper_closed"],
        source_detail=record["source_detail"],
    )
