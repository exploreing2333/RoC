"""Direct recovery eligibility from existing local ACKs, without another query."""

import math

REPEATED = "repeated_local_failure"
LIMIT = "local_control_limit"
SUSTAINED = "sustained_goal_recovery"


def _goal(value):
    return tuple(
        value.get(k) for k in ("instance_id", "committed_idx", "current_subtask")
    )


def _description(assessment):
    """An actor's current action description is evidence, never goal identity."""
    return assessment.get("current_subgoal", "").strip()


def _ends_recovery(event):
    if event["event"] == "cancel_unexecuted_for_completion":
        return True
    if event["event"] != "interaction_handback":
        return False
    assessment = event.get("assessment") or {}
    # Closing a local grip/release scope may accompany the next correction of
    # the SAME unfinished goal. Only that explicit continuation preserves proof.
    # Ordinary/aligned handback and legacy events without assessment retire it.
    return not (
        (event.get("continuation") or {}).get("mode") in ("edit", "eef")
        and assessment.get("intent_status") == "misaligned"
        and assessment.get("execution_status") in ("progressing", "recovered")
        and _description(assessment)
    )


def _same_eef_target(first, second):
    """Merge bounded continuations, including numerical drift of a held arm."""
    if first.get("mode") != "eef" or second.get("mode") != "eef":
        return False
    for arm in ("left", "right"):
        a, b = first["target"][arm], second["target"][arm]
        if a["gripper_closed"] != b["gripper_closed"]:
            return False
        if math.dist(a["position"], b["position"]) > 0.001:
            return False
        qa, qb = a["quaternion_wxyz"], b["quaternion_wxyz"]
        norm = math.sqrt(sum(v * v for v in qa) * sum(v * v for v in qb))
        if (
            not norm
            or 2 * math.acos(min(1.0, abs(sum(x * y for x, y in zip(qa, qb))) / norm))
            > 0.01
        ):
            return False
    return True


def evidence(session):
    """Return host-only prerequisites; the actor still judges the same error.

    A call, a predicted outcome, a policy prefix or a rejected zero-ACK command
    cannot become an executed correction attempt. Resolved interactions and
    semantic occurrences bound this proof. The recovery objective is the committed
    subtask in this unresolved interval, not the actor's changing waypoint prose.
    A later successful waypoint does not erase its failure. Eligibility never
    selects a mode or asserts that recovery is still needed at the current review.
    """
    if session.owner != "system0" or int(session.task.take_action_cnt) == 0:
        return {}
    goal = _goal(session._condition_summary())
    barrier = max(
        (
            e["step_id"]
            for e in getattr(session, "mixed_grasp_events", [])
            if _ends_recovery(e)
        ),
        default=-1,
    )
    current = int(session.task.take_action_cnt)
    previous = current
    corrections, seen = [], set()
    goal_record = dict(zip(("instance_id", "committed_idx", "current_subtask"), goal))
    result = {}
    for segment in reversed(session.segments):
        if (
            _goal(segment.get("subtask_before") or {}) != goal
            or _goal(segment.get("subtask_after") or {}) != goal
            or segment["start_step"] < barrier
            or segment["end_step"] != previous
        ):
            break
        if segment.get("source") == "SYSTEM0_POLICY":
            # A reviewed policy prefix may only reveal the previous correction's
            # result. Motion alone neither proves recovery nor creates another
            # local correction. Keep scanning the same unresolved occurrence;
            # verified handback and semantic boundaries above still clear proof.
            if (
                segment.get("executed_steps", 0) <= 0
                or segment["end_step"] <= segment["start_step"]
            ):
                break
            previous = segment["start_step"]
            continue
        review = segment.get("candidate_review") or {}
        response = segment.get("response") or {}
        assessment = response.get("assessment") or {}
        if (
            not review
            or response.get("mode") not in ("edit", "eef")
            or review["source_chunk_serial"] >= session._chunk_serial
            or review["proposal_id"] in seen
        ):
            break
        if not corrections and segment["end_step"] == current:
            status = segment.get("controller_status") or {}
            if status.get("status") in (
                "rejected_ik",
                "rejected_self_collision",
                "tracking_failed",
            ):
                result[LIMIT] = dict(
                    goal=goal_record,
                    subgoal=_description(assessment),
                    status=status["status"],
                    at_step=current,
                )
        if (
            segment.get("executed_steps", 0) <= 0
            or segment["end_step"] <= segment["start_step"]
            or assessment.get("intent_status") != "misaligned"
        ):
            break
        if not _description(assessment):
            break
        corrections.append(segment)
        seen.add(review["proposal_id"])
        previous = segment["start_step"]

    # Assessments describe the state BEFORE their segment. A failure reported
    # before a distinct repair is feedback on the previous executed attempt;
    # it is not a predicted outcome of the new repair. Keep that bound pair
    # through later waypoints in this unresolved goal, until a real boundary.
    groups = []
    anchor = None
    failure = None
    failure_description = None
    for segment in reversed(corrections):
        response = segment["response"]
        if (
            response["assessment"].get("execution_status") == "failed"
            and failure is None
        ):
            failure = segment["start_step"]
            failure_description = _description(response["assessment"])
        if groups and _same_eef_target(response, anchor):
            groups[-1]["end"] = segment["end_step"]
            continue
        group = dict(
            subgoal=_description(response["assessment"]),
            start=segment["start_step"],
            end=segment["end_step"],
        )
        if groups and response["assessment"].get("execution_status") == "failed":
            result[REPEATED] = dict(
                goal=goal_record,
                subgoal=_description(response["assessment"]),
                attempts=[groups[-1], group],
                failure_reported_at=segment["start_step"],
            )
        groups.append(group)
        anchor = response
        # A reported policy/goal failure need not be reported again as failed
        # robot motion. Two distinct executed repairs plus recurring unsuitable
        # policy intent may already be sustained recovery of that same goal.
        if (
            REPEATED not in result
            and SUSTAINED not in result
            and failure is not None
            and len([g for g in groups if g["start"] >= failure]) >= 2
        ):
            result[SUSTAINED] = dict(
                goal=goal_record,
                subgoal=failure_description,
                attempts=groups[-2:],
                failure_reported_at=failure,
            )
    if REPEATED in result:
        result.pop(SUSTAINED, None)  # One compact proof for the same recovery.
    return result


def filter_decisions(session, packet):
    packet.pop("recovery_context", None)
    if "takeover" not in packet["allowed_decisions"]:
        return
    proof = evidence(session)
    if not proof:
        packet["allowed_decisions"].remove("takeover")
    else:
        # Small host-derived references to already recorded decisions/ACKs;
        # no image replay, new model assessment, counter or automatic takeover.
        packet["recovery_context"] = dict(
            provenance="recorded_actor_assessment_and_executed_ACKs", eligible=proof
        )


def validate(session, response):
    route = response.get("reason")
    proof = evidence(session).get(route)
    assessment = response.get("assessment") or {}
    if (
        proof is None
        or not proof["subgoal"]
        or not _description(assessment)
        or _goal(proof["goal"]) != _goal(session._condition_summary())
    ):
        raise ValueError(
            "Direct recovery requires repeated executed local corrections or current local control-limit evidence in the unresolved committed subtask"
        )
    if assessment.get("intent_status") != "misaligned":
        raise ValueError(
            "An aligned fresh candidate may self-recover; uncertainty does not justify direct escalation"
        )
    allowed = (
        ("failed", "progressing", "recovered")
        if route in (REPEATED, SUSTAINED)
        else ("failed",)
    )
    if assessment.get("execution_status") not in allowed:
        raise ValueError(
            "Direct recovery requires a retained goal failure or current local control failure; uncertainty alone is insufficient"
        )
    return proof
