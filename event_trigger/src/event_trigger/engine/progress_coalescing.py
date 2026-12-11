"""Reuse an assessed progress alarm only inside its exact approved prefix."""

from .combined_session import write_json

KINDS = {"PROGRESS_DECLINE", "PROGRESS_STAGNATION"}


def coalesce(session, name, source, progress, drawdown, span):
    response = getattr(session, "_mixed_response", None) or {}
    prefix = getattr(session, "_pending_system0_prefix", None) or {}
    packet = getattr(session, "packet", None) or {}
    assessment = response.get("assessment") or {}
    steps = response.get("steps")
    if (
        name not in KINDS
        or getattr(session, "owner", None) != "system0"
        or response.get("mode") not in ("approve", "keep_system0")
        or type(steps) is not int
        or not 1 <= steps <= 32
        or assessment.get("intent_status") != "aligned"
        or assessment.get("execution_status")
        not in ("progressing", "recovered", "failed")
        or prefix.get("requested_steps") != steps
        or prefix.get("start_step") != packet.get("step_id")
        or packet.get("request_id") != response.get("request_id")
        or packet.get("owner_epoch") != session.owner_epoch
        or packet.get("semantic_version") != session.semantic_version
        or prefix.get("source_chunk_serial") != session._chunk_serial
        or (packet.get("system0_proposal") or {}).get("proposal_id")
        != response.get("proposal_id")
    ):
        return False
    now = int(session.task.take_action_cnt)
    start = prefix["start_step"]
    if not start < now < start + steps:
        return False
    state = session._condition_summary()
    previous_state = packet.get("system05") or {}
    if any(
        state.get(k) != previous_state.get(k)
        for k in ("committed_idx", "current_subtask")
    ):
        return False
    event = packet.get("supervisor_event") or {}
    events = [event, *event.get("additional_events", [])]
    stride = getattr(session.model, "progress_stride", 1)
    first_source = source - (len(getattr(session, "_trend_raw", [])) - 1) * stride
    for prior in events:
        if prior.get("type") not in {kind + "_REVIEW" for kind in KINDS}:
            continue
        old = prior.get("evidence") or {}
        needed = ("source_obs_id", "smooth_progress", "drawdown", "progress_span")
        if any(type(old.get(k)) not in (int, float) for k in needed):
            continue
        if not first_source <= old["source_obs_id"] < source:
            continue
        # Reuse the existing material-worsening scales. Do not rebase numeric
        # history, stage age, thresholds, or the actor's observation endpoint.
        if (
            progress <= old["smooth_progress"] - 0.05
            or drawdown >= old["drawdown"] + 0.05
            or span >= old["progress_span"] + 0.10
        ):
            continue
        records = getattr(session, "_coalesced_progress_reviews", [])
        key = (response["request_id"], name)
        if not any((r["request_id"], r["kind"]) == key for r in records):
            records.append(
                dict(
                    request_id=response["request_id"],
                    kind=name,
                    at_step=now,
                    source_obs_id=source,
                    reviewed_at_step=start,
                    exact_prefix_endpoint=start + steps,
                    proposal_id=response["proposal_id"],
                    outcome="unverified",
                )
            )
            session._coalesced_progress_reviews = records
            write_json(session.output / "coalesced_progress_reviews.json", records)
        return True
    return False
