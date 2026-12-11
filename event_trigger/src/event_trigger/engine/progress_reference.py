"""A rejected completion estimate is not a verified progress high-water mark."""

from copy import deepcopy
from statistics import median


def identity(session):
    state = session._condition_summary()
    return (session.semantic_version, state["committed_idx"], state["current_subtask"])


def acknowledge(session):
    """Called only after validated ordinary delegation, before any new motion."""
    response = getattr(session, "_mixed_response", None) or {}
    assessment = response.get("assessment") or {}
    event = session.current_event or {}
    # A combined independent alarm must remain independently reviewable. Do not
    # rebase failure/uncertainty, manual corrections, or a mere progress review.
    if (
        session.owner != "system0"
        or response.get("mode") != "keep_system0"
        or "steps" in response
        or assessment.get("execution_status") != "progressing"
        or assessment.get("intent_status") != "aligned"
        or event.get("type") != "SUBTASK_SUBMISSION_REVIEW"
        or event.get("additional_events")
        or event.get("closure_evidence")
    ):
        return None
    pending = session._pending_transition() or {}
    if not pending.get("proposal_id"):
        return None
    binding = (identity(session), session.owner_epoch, pending["proposal_id"])
    if (getattr(session, "_decline_reference", None) or {}).get("binding") == binding:
        return None
    record = dict(
        binding=binding,
        after_ack=int(session.task.take_action_cnt),
        request_id=response["request_id"],
        raw=[],
        smooth=[],
        source=None,
        baseline_ready=False,
    )
    session._decline_reference = record
    name = "PROGRESS_DECLINE"
    session._trend_streaks.pop(name, None)
    session._trend_latched.discard(name)
    session._trend_last_reviewed_chunk.pop(name, None)
    getattr(session, "_trend_review_evidence", {}).pop(name, None)
    # This receipt changes neither the original numeric record nor stage age.
    return {
        key: deepcopy(record[key]) for key in ("binding", "after_ack", "request_id")
    }


def drawdown(session, row, default):
    reference = getattr(session, "_decline_reference", None)
    if not reference:
        return default
    pending = session._pending_transition() or {}
    if (
        reference["binding"][:2] != (identity(session), session.owner_epoch)
        or pending.get("proposal_id") != reference["binding"][2]
    ):
        session._decline_reference = None
        return default
    source = int(row["env_step"])
    if source <= reference["after_ack"]:
        return 0.0
    stride = getattr(session.model, "progress_stride", 1)
    if reference["source"] is not None and source != reference["source"] + stride:
        reference["raw"], reference["smooth"] = [], []
        reference["baseline_ready"] = False
    reference["source"] = source
    reference["raw"].append(float(row["local_progress"]))
    samples = 8 // stride + 1
    window = reference["raw"][-samples:]
    if not reference["baseline_ready"]:
        # A reviewed premature completion peak can continue after the review.
        # Establish a fresh reference only after a contiguous stable 8-ACK
        # interval. Once established, never suppress a new sustained decline.
        # Stage-age, stagnation, other alerts and raw samples remain untouched.
        if len(window) < samples or max(window) - min(window) >= 0.1:
            return 0.0
        reference["baseline_ready"] = True
    if (len(reference["raw"]) - 1) * stride < 7:
        return 0.0
    value = float(median(reference["raw"][-(8 // stride) :]))
    reference["smooth"].append(value)
    return max(reference["smooth"][-(64 // stride + 1) :]) - value
