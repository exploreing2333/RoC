"""Deliver soft notifications at the next review of an explicitly approved press."""

from copy import deepcopy
from itertools import islice

import numpy as np


def _binding(session):
    approval = getattr(session, "_active_action_review", None)
    response = getattr(session, "_mixed_response", None) or {}
    if not approval or response.get("mode") not in ("approve", "keep_system0"):
        return None
    now = int(session.task.take_action_cnt)
    used = approval["executed_steps"]
    steps = approval["requested_steps"]
    proposal = (session.packet or {}).get("system0_proposal") or {}
    goal = session._condition_summary()
    if (
        not 0 < used < steps <= 32
        or response.get("steps") != steps
        or now != approval["start_step"] + used
        or (response.get("assessment") or {}).get("intent_status") != "aligned"
        or session.owner != "system0"
        or proposal.get("owner_epoch") != session.owner_epoch
        or proposal.get("semantic_version") != session.semantic_version
        or approval["source_chunk_serial"] != session._chunk_serial
        or session.request_id != approval["request_id"]
        or response["request_id"] != session.request_id
        or response.get("proposal_id") != approval["proposal_id"]
        or proposal.get("proposal_id") != approval["proposal_id"]
        or any(
            approval["approved_goal"].get(k) != goal.get(k)
            for k in ("instance_id", "committed_idx", "current_subtask")
        )
    ):
        return None
    rest = list(islice(session.model.pending_actions, steps - used))
    if len(rest) != steps - used or not np.array_equal(
        rest, approval["actions_qpos"][used:]
    ):
        return None
    return approval


def hold(session, event):
    if not event:
        return event
    response = getattr(session, "_mixed_response", None) or {}
    kind = event["type"]
    if kind == "SUBTASK_SUBMISSION_REVIEW":
        # The initially approved approach cannot finish a press before its stroke.
        if (
            (session.current_event or {}).get("type") != "INITIAL_REVIEW"
            or not response.get("press_arms")
            or session._is_terminal_candidate(event["evidence"]["candidate_subtask"])
            or any(
                c.get("low") is not None or c.get("end") is not None
                for c in session._press_cycles().values()
            )
        ):
            return event
    elif kind == "PROGRESS_DECLINE_REVIEW":
        if (
            response.get("press_low_decision") != "policy_continue"
            or event["evidence"].get("recheck_reason") != "first"
        ):
            return event
    else:
        return event
    approval = _binding(session)
    if approval is None or getattr(session, "_held_prefix_notice", None):
        return event
    session._held_prefix_notice = dict(
        event=deepcopy(event),
        step=int(session.task.take_action_cnt),
        endpoint=approval["start_step"] + approval["requested_steps"],
        request=session.request_id,
        epoch=session.owner_epoch,
        semantic=session.semantic_version,
        instance=approval["approved_goal"]["instance_id"],
        proposal=approval["proposal_id"],
    )
    return None


def deliver(session, event):
    notice = getattr(session, "_held_prefix_notice", None)
    if not notice:
        return event
    now = int(session.task.take_action_cnt)
    if (
        session.request_id != notice["request"]
        or session.owner != "system0"
        or session.owner_epoch != notice["epoch"]
        or session.semantic_version != notice["semantic"]
        or session._condition_summary().get("instance_id") != notice["instance"]
    ):
        session._held_prefix_notice = None
        return event
    if event is None and now < notice["endpoint"] and _binding(session):
        return None
    session._held_prefix_notice = None
    deferred = notice["event"]
    if deferred["type"] == "SUBTASK_SUBMISSION_REVIEW":
        pending = session._pending_transition() or {}
        if pending.get("proposal_id") != deferred["evidence"]["proposal_id"]:
            return event
    receipt = dict(
        first_seen_step=notice["step"],
        delivered_step=now,
        approved_endpoint=notice["endpoint"],
        source_proposal=notice["proposal"],
    )
    deferred["prefix_notice_delivery"] = receipt
    if not event:
        return deferred
    event = deepcopy(event)
    event.setdefault("additional_events", []).append(deferred)
    reasons = event.setdefault("combined_trigger_reasons", [event["type"]])
    if deferred["type"] not in reasons:
        reasons.append(deferred["type"])
    return event
