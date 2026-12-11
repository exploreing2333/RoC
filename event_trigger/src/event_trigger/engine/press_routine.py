"""Event-driven press policy continuation with passive stroke evidence.

Declared pressing uses sparse review scheduling without an automatic EEF action.
Only an explicit actor decision may correct motion.
Robot travel does not prove actuation; semantic and outcome checks stay separate.
"""

from copy import deepcopy
from .interaction_geometry import coordinate, directions

from . import press_stroke as stroke


def enabled(session):
    if not getattr(session, "_press_arms", lambda: set())():
        return False
    from event_trigger import bindings

    raw = getattr(session, "press_routine_config", None)
    if raw is None:
        raw = (bindings._settings or {}).get("press_routine", {})
    return not raw or raw.get("enabled") is not False


def available(session):
    if not enabled(session) or session.owner != "system0" or not session._press_arms():
        return False
    if session._press_profile.get("routine_manual"):
        return False
    scope = session._mixed_grasp_scope()
    return scope is None or (
        set(scope["goals"].values()) == {"press"} and scope.get("stage_outcome_review")
    )


def suppress_nominal_review(session):
    from .press_continuation import active

    if not available(session) or (
        session._mixed_grasp_scope() is not None and not active(session)
    ):
        return False
    if any(session._acquisition_cues().values()):
        return False
    from .release_cue import release_cues

    actions = list(session.model.pending_actions)[
        : min(32, max(0, int(session.task.step_lim - session.task.take_action_cnt)))
    ]
    return not release_cues(
        actions,
        session._grippers(),
        session._acquired_grasp_arms,
        session._chunk_serial,
    )


def bind_manual(session, response):
    if (
        enabled(session)
        and session._press_profile
        and response.get("mode") in ("edit", "eef", "takeover")
    ):
        # A real actor correction leaves policy continuation for explicit review.
        session._press_profile["routine_manual"] = True


def record_ack(session, row):
    if not enabled(session) or not session._press_arms():
        return
    if session.owner != "system0" or session._press_profile.get("routine_manual"):
        return
    profile = session._press_profile
    from .press_lowpoint import _localized

    observed = []
    for arm in ("left", "right"):
        phase = stroke.active_stroke(
            session._experience,
            profile["entry_step_id"],
            row["after_step_id"],
            arm,
            directions(session),
        )
        if (
            phase
            and arm not in session._acquired_grasp_arms
            and _localized(session, dict(phase, at_ack=row["after_step_id"]))
        ):
            observed.append(phase)
    reconcile_arms(session, observed)
    for arm in session._press_arms():
        cycles = session._press_cycles()
        cycle = cycles.get(arm)
        phase = stroke.active_stroke(
            session._experience,
            profile["entry_step_id"],
            row["after_step_id"],
            arm,
            directions(session),
        )
        if cycle is None or (
            cycle.get("end") is not None
            and phase
            and phase["start_ack"] >= cycle["end"]
        ):
            if phase is None or not _localized(
                session, dict(phase, at_ack=row["after_step_id"])
            ):
                continue
            if cycle is not None:
                profile.setdefault("routine_previous_attempts", []).append(
                    deepcopy(cycle)
                )
            cycle = cycles[arm] = dict(
                start=phase["start_ack"],
                low=phase["low_ack"],
                low_z=phase["low_z"],
                end=None,
                provenance="operator_authorized_policy_load",
            )
        z = coordinate(row["after_eef"][arm]["position"], arm, directions(session))
        if cycle.get("end") is None:
            if z < cycle["low_z"]:
                cycle.update(low=row["after_step_id"], low_z=z)
            from .press_cycles import UNLOAD_M

            if cycle["low"] > cycle["start"] and z - cycle["low_z"] >= UNLOAD_M:
                cycle.update(end=row["after_step_id"], after=row["after_step_id"])


def reconcile_arms(session, occurrences):
    """Record localized motion candidates without assigning interaction roles."""
    profile = session._press_profile or {}
    if (
        not enabled(session)
        or session.owner != "system0"
        or not profile.get("arms")
        or profile.get("routine_manual")
        or profile.get("low_confirmation")
        or profile.get("outcome_verified")
        or profile.get("goal") != session._operation_goal()
    ):
        return
    scope = session._mixed_grasp_scope()
    if scope and set(scope["goals"].values()) != {"press"}:
        return
    actual = set(profile.get("motion_candidate_arms", ())) | {
        i["arm"] for i in occurrences
    }
    if not actual or actual == set(profile.get("motion_candidate_arms", ())):
        return
    profile["motion_candidate_arms"] = tuple(sorted(actual))
    session._record_mixed_grasp(
        "press_motion_candidates",
        declared_arms=list(profile["arms"]),
        candidate_arms=sorted(actual),
        at_ack=int(session.task.take_action_cnt),
        object_effect_inferred=False,
    )


def deliver_repeat_decline(session, event):
    """Deliver the first isolated numeric dip alongside the next repeat-press decision."""
    profile = session._press_profile or {}
    binding = profile.get("repeat_press_binding")
    notice = profile.get("repeat_decline_notice")
    if (
        not binding
        or not notice
        and (not event or event.get("type") != "PROGRESS_DECLINE_REVIEW")
    ):
        return event
    current = session._condition_summary()
    identity = (
        current["instance_id"],
        session.owner_epoch,
        session.semantic_version,
        session.memory_version,
    )
    if identity != binding or session.owner != "system0":
        profile.pop("repeat_decline_notice", None)
        return event

    now = int(session.task.take_action_cnt)
    pending = session._pending_transition()
    same_target = (
        not pending or pending.get("candidate_subtask") == current["current_subtask"]
    )
    ordinary = (
        same_target
        and available(session)
        and session.awaiting_successor is None
        and session.task_completion_review is None
        and session._observation_due_step is None
    )
    if notice:
        if ordinary and event is None and now < notice["deadline"]:
            return None
        del profile["repeat_decline_notice"]
        prior = dict(
            notice["event"], first_seen_step=notice["step"], delivered_step=now
        )
        if event is None:
            return prior
        # Preserve the independent trigger and the timestamp of the numeric dip.
        result = deepcopy(event)
        result.setdefault("additional_events", []).append(prior)
        reasons = result.setdefault("combined_trigger_reasons", [event["type"]])
        if prior["type"] not in reasons:
            reasons.append(prior["type"])
        return result

    approval = getattr(session, "_active_action_review", None)
    prefix_in_flight = (
        approval and approval["executed_steps"] < approval["requested_steps"]
    )
    if (
        not ordinary
        or prefix_in_flight
        or (event.get("evidence") or {}).get("recheck_reason") != "first"
        or event.get("additional_events")
        or event.get("closure_evidence")
        or set(event.get("combined_trigger_reasons", ())) - {event["type"]}
    ):
        return event
    # Stop within one policy horizon even if the score recovers and no other
    # event occurs. This neither approves a prefix nor commits the occurrence.
    budget = min(
        32, int(session.system0_review_prefix), int(session.task.step_lim) - now - 1
    )
    if budget <= 0:
        return event
    profile["repeat_decline_notice"] = dict(
        step=now, deadline=now + budget, event=deepcopy(event)
    )
    return None


def attach(session, packet):
    if enabled(session) and not packet.get("rollout_finished"):
        packet["press_execution_profile"] = dict(
            execution="event_driven_policy",
            automatic_depth_extension=False,
            source="SYSTEM0_POLICY",
            active=available(session),
            review="Semantic/progress events, explicit observation endpoints and actual abnormalities remain reviewed",
            actuation_success_inferred=False,
        )


def defer_same_label(session, pending):
    """Coalesce only a premature repeated occurrence with its mandatory low review.

    No semantic commit, announcement or action approval is made here. Other
    supervisor events remain live, including progress/stagnation and releases.
    """
    if not available(session):
        return False
    from .press_lowpoint import confirmed, window, candidates

    if confirmed(session) or window(session) or candidates(session):
        return False
    if any(c.get("end") is not None for c in session._press_cycles().values()):
        return False
    active = session._condition_summary()
    normalize = lambda x: " ".join(str(x).casefold().split())
    if normalize(pending.get("candidate_subtask")) != normalize(
        active["current_subtask"]
    ):
        return False
    try:
        session._validate_provider_candidate(
            pending, active, memory_version=session.memory_version
        )
    except (ValueError, AttributeError):
        return False
    if (
        session.awaiting_successor is not None
        or session.task_completion_review is not None
    ):
        return False
    # A prior explicit prefix still owns its observation endpoint. Deferral
    # only avoids this semantic notification; it never enlarges that prefix.
    session._press_profile["deferred_successor"] = dict(
        proposal_id=pending["proposal_id"],
        occurrence=active["instance_id"],
        reason="Premature same-label proposal retained until the mandatory loaded-low review",
    )
    return True
