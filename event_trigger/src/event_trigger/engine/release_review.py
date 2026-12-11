"""Coalesce routine release feedback with the next real event.

Only an entire aligned, successfully executed policy candidate can defer the
release-only window. Actual opening is scheduling evidence, not placement truth.
The unresolved scope remains available for the next outcome/intent judgment.
"""

from copy import deepcopy


def expected_release(session, arms):
    """Defer only an ordinary release after an evidenced aligned acquisition.

    This changes scheduling, not outcome or command authorization: the ordinary
    policy owns execution, all independent event checks remain active, and the
    release obligation is carried to their next review.
    """
    goal = session._condition_summary()
    for arm in arms:
        fact = next(
            (
                row
                for row in reversed(session.mixed_grasp_events)
                if arm in row.get("acquired_arms", [])
                or row.get("release_outcomes", {}).get(arm) == "retained"
            ),
            None,
        )
        if (
            not fact
            or (fact.get("scope") or {}).get("instance_id") != goal.get("instance_id")
            or (fact.get("scope") or {}).get("owner_epoch") != session.owner_epoch
            or (fact.get("assessment") or {}).get("intent_status") != "aligned"
        ):
            return False
    return bool(arms)


def defer_entry(session, cue):
    scope = session._mixed_grasp_scope()
    arms = {row["arm"] for row in cue.get("releases", [])}
    if (
        not scope
        or set(scope["goals"].values()) != {"release"}
        or cue.get("trends")
        or cue.get("closures")
        or cue.get("presses")
        or session._press_cycles()
        or scope.get("press_motion")
        or not expected_release(session, arms)
    ):
        return False
    scope["release_review_deferred"] = dict(
        start_ack=int(session.task.take_action_cnt),
        outcome="unverified",
        source="ordinary_policy_release_after_verified_acquisition",
    )
    session._record_mixed_grasp(
        "release_entry_coalesced",
        cue=deepcopy(cue),
        continuation="ordinary_policy_until_next_independent_event",
    )
    session._hybrid_active = False
    session._contact_monitor = "release"
    return True


def execution_exception(session):
    scope = session._mixed_grasp_scope()
    if (
        session.owner != "system0"
        or not scope
        or not scope.get("release_review_deferred")
        or not session._experience
    ):
        return None
    row = session._experience[-1]
    status = row.get("controller_status") or {}
    if status.get("executed") is False or status.get("tracking_ok") is False:
        return dict(
            type="INTERACTION_MIX_REVIEW",
            layer="ACTION",
            blocking=True,
            evidence=dict(
                deferred_release_execution_exception=True,
                at_ack=row["after_step_id"],
                controller_status=deepcopy(status),
            ),
        )
    return None


def open_command_complete(session, arm, opening):
    """Own-robot command semantics, never object release or placement evidence.

    Native adapters may distinguish starting to open from completing that
    command phase. Adapters without this capability keep their existing binary
    command convention. Candidate actions never satisfy this actual-state gate.
    """
    if opening < 0.5:
        return False
    robot = getattr(session.native, "robot", None)
    predicate = getattr(robot, f"is_{arm}_gripper_open", None)
    return bool(predicate()) if callable(predicate) else True


def defer_completed_prefix(session):
    scope = session._mixed_grasp_scope()
    if (
        not scope
        or scope.get("release_review_deferred")
        or session.owner != "system0"
        or not scope.get("goals")
        or set(scope["goals"].values()) != {"release"}
        or scope.get("press_motion")
        or session._press_cycles()
    ):
        return False
    response = getattr(session, "_mixed_response", None) or {}
    assessment = response.get("assessment") or {}
    if (
        response.get("mode") not in ("approve", "keep_system0")
        or assessment.get("intent_status") != "aligned"
        or assessment.get("execution_status") not in ("progressing", "recovered")
    ):
        return False
    prefix = getattr(session, "_pending_system0_prefix", None) or {}
    snapshot = getattr(session, "_action_review_snapshot", None) or {}
    count = response.get("steps")
    now = int(session.task.take_action_cnt)
    # A selected shorter observation endpoint must still return to the actor.
    if (
        type(count) is not int
        or count != len(snapshot.get("actions", ()))
        or count != prefix.get("requested_steps")
        or now != prefix.get("start_step", now) + count
        or getattr(session, "_observation_due_step", None) != now
    ):
        return False
    approval = session.action_reviews[-1] if session.action_reviews else {}
    if (
        approval.get("request_id") != response.get("request_id")
        or approval.get("proposal_id") != response.get("proposal_id")
        or approval.get("executed_steps") != count
    ):
        return False
    rows = session._experience[-count:]
    if (
        len(rows) != count
        or rows[0]["before_step_id"] != prefix["start_step"]
        or rows[-1]["after_step_id"] != now
        or any(
            r["source"] != "SYSTEM0_POLICY"
            or (r.get("controller_status") or {}).get("tracking_ok") is False
            or (r.get("controller_status") or {}).get("executed") is False
            for r in rows
        )
    ):
        return False
    openings = session._grippers()
    if any(
        not scope.get("release_opening_observed", {}).get(arm)
        or float(openings[0 if arm == "left" else 1]) < 0.5
        for arm in scope["goals"]
    ):
        return False
    scope["release_review_deferred"] = dict(
        start_ack=prefix["start_step"], end_ack=now, outcome="unverified"
    )
    session._record_mixed_grasp(
        "release_review_deferred",
        continuation="ordinary_policy_until_next_independent_event",
    )
    session._hybrid_active = False
    session._contact_monitor = "release"
    session._grasp_continuation = None
    session._contact_review_after_prefix = False
    return True


def resume_at_event(session, event):
    """A real cue/semantic/progress event judges the preserved result jointly."""
    scope = session._mixed_grasp_scope()
    if event is not None and scope and scope.get("release_review_deferred"):
        pending = scope.pop("release_review_deferred")
        pending["end_ack"] = int(session.task.take_action_cnt)
        event.setdefault("evidence", {})["deferred_release"] = deepcopy(pending)
        session._record_mixed_grasp("release_review_resumed", trigger=event["type"])
    return event
