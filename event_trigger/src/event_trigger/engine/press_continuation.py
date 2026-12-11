"""Resume an aligned operator press routine after a real stage review.

This is execution, not a wait/defer decision or a semantic commit. A fresh
localized loaded-low boundary before ascent, or an independent event, returns control.
The exact-prefix path and its observation endpoints remain separate.
"""

from copy import deepcopy


def offered(packet):
    return bool(
        (packet.get("press_execution_profile") or {}).get("continue_current_press")
    )


def eligible(session, packet):
    from .press_routine import available
    from .press_lowpoint import confirmed
    from .hybrid_session import requires_action_prefix

    scope = session._mixed_grasp_scope()
    events = [packet.get("supervisor_event") or {}]
    for event in events:
        events.extend(event.get("additional_events", []))
    receipt = confirmed(session)
    return bool(
        available(session)
        and not (receipt and receipt["retreated"])
        and scope
        and scope.get("stage_outcome_review")
        and not scope.get("routine_abnormal")
        and packet.get("system0_proposal")
        and not packet.get("rollout_finished")
        and packet.get("step_id", 0) > 0
        and not packet.get("task_completion_review")
        and session.awaiting_successor is None
        and not session._press_profile.get("outcome_verified")
        and not any(requires_action_prefix(event) for event in events)
    )


def attach(session, packet):
    if eligible(session, packet):
        from .press_lowpoint import confirmed

        receipt = confirmed(session)
        packet["press_execution_profile"]["continue_current_press"] = dict(
            mode="keep_system0",
            steps=None,
            boundary=(
                "Actual retreat of this confirmed stroke, or an independent event"
                if receipt
                else "Next localized loaded low before ascent, or an independent event"
            ),
            semantics="Execute the aligned current goal; no completion claim or transition commit",
        )
        if "keep_system0" not in packet["allowed_decisions"]:
            packet["allowed_decisions"].append("keep_system0")


def _identity(session):
    pending = session._pending_transition() or {}
    return dict(
        goal=list(session._operation_goal()),
        owner_epoch=session.owner_epoch,
        semantic_version=session.semantic_version,
        pending_proposal_id=pending.get("proposal_id"),
    )


def active(session):
    binding = getattr(session, "_press_continuation", None)
    if binding is None:
        return False
    current = _identity(session)
    # A newly arrived proposal is an independent event, handled by the normal
    # supervisor. An existing pending proposal must not mutate in the background.
    if (
        session.owner != "system0"
        or any(
            current[k] != binding[k]
            for k in ("goal", "owner_epoch", "semantic_version")
        )
        or binding["pending_proposal_id"] is not None
        and current["pending_proposal_id"] != binding["pending_proposal_id"]
    ):
        from event_trigger.policy_agent.robodojo.io import ControllerContractError

        raise ControllerContractError(
            "Press continuation binding changed before dispatch; no replay"
        )
    return True


def run(session, response):
    if not offered(session.packet) or not eligible(session, session.packet):
        raise ValueError("Current press routine continuation is not available")
    if any(
        k in response
        for k in (
            "steps",
            "press_actuation_steps",
            "press_actions",
            "interaction_outcome",
            "edit",
            "target",
        )
    ):
        raise ValueError("Routine continuation selects no prefix or verified outcome")
    assessment = response.get("assessment") or {}
    if assessment.get("intent_status") != "aligned" or assessment.get(
        "execution_status"
    ) not in ("progressing", "uncertain", "failed"):
        raise ValueError(
            "Press continuation requires aligned current policy intent and an unresolved current goal"
        )
    # The previous attempt's failure and the next candidate's intent are
    # independent judgments. An aligned policy recovery retains the same goal;
    # it neither rewrites failure as uncertainty nor authorizes agent motion.
    # Mechanical retreat and an offered successor do not establish an at-target
    # attempt. The actor may continue the current occurrence when its execution
    # is still unresolved and the exact policy intent is aligned. A verified
    # outcome remains excluded by eligible(); this never commits a new count.
    # Reuse the native assessment and exact current candidate validator. This
    # checks intent before normal delegation; it creates no prefix approval.
    session._validate_mixed(response)
    binding = dict(
        _identity(session),
        start_ack=int(session.task.take_action_cnt),
        request_id=session.request_id,
    )
    from .press_lowpoint import confirmed

    receipt = confirmed(session)
    if receipt:
        binding["confirmed_effect_ack"] = receipt["effect_ack"]
    session._press_continuation = binding
    session._mixed_response = deepcopy(response)
    try:
        return session.run_until_event(
            request_id=response["request_id"],
            reason=response["reason"],
            proposal_id=response["proposal_id"],
        )
    finally:
        session._press_continuation = None
        session._mixed_response = None


def finish_review(session):
    """A new event ends delegation before its next decision is constructed."""
    binding = getattr(session, "_press_continuation", None)
    if binding is not None:
        session._record_mixed_grasp(
            "routine_continuation_end",
            binding=deepcopy(binding),
            end_step=int(session.task.take_action_cnt),
            boundary=deepcopy(session._next_event),
        )
        session._press_continuation = None


def completion_event(session):
    """A resolved press may finish retreat, never roll into another stroke.

    Only an open-ended host continuation is bounded here. Exact action prefixes
    retain their selected endpoint and existing phase guard. This event reuses
    the effect receipt; it asks for no second visual judgment or automatic count.
    """
    binding = getattr(session, "_press_continuation", None)
    if binding is None or session.owner != "system0":
        return None
    active(session)
    from .press_lowpoint import confirmed

    receipt = confirmed(session)
    if not receipt or not receipt["retreated"]:
        return None
    pending = session._pending_transition()
    if pending:
        session._announced_transition_ids.discard(str(pending["proposal_id"]))
    return dict(
        type="PRESS_RETREAT_COMPLETE_REVIEW",
        layer="SUBTASK",
        blocking=True,
        evidence=dict(
            effect_ack=receipt["effect_ack"],
            completion_basis=receipt["basis"],
            actual_retreat=True,
            reuse_confirmed_effect=True,
            pending_proposal_id=pending.get("proposal_id") if pending else None,
        ),
    )
