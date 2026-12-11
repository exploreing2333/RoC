"""Actor-approved exact successor, committed only after its bound press motion.

Preparation is not completion. This transaction never manufactures an actor
request, approves an unseen candidate, or reuses a consumed action approval.
"""

from copy import deepcopy
from .combined_session import write_json


def schema(proposal_id=None, *, classify=False):
    from event_trigger.interaction_intent import (
        PRESS_PREPARATION_ARMS_SCHEMA,
        LOADING_DIRECTIONS_SCHEMA,
    )

    text = dict(type="string")
    result = dict(
        type="object",
        properties=dict(
            proposal_id=(
                dict(type="string", enum=[proposal_id]) if proposal_id else text
            ),
            reason=text,
            other_requirements_satisfied=dict(type="boolean", enum=[True]),
            press_arms=dict(
                type="array",
                items=dict(type="string", enum=["left", "right"]),
                maxItems=2,
            ),
        ),
        required=[
            "proposal_id",
            "reason",
            "other_requirements_satisfied",
            "press_arms",
        ],
        additionalProperties=False,
        description="Optional: approve this visible actionable successor after the selected press/retreat. "
        "All other requirements must already hold. press_arms describes the successor. "
        "Execution failure, changed identity/proposal or independent events cancel commit. "
        "Omit to keep the observation endpoint.",
    )
    if classify:
        from event_trigger.interaction_intent import FINAL_STAGE_SCHEMA

        result["properties"]["final_policy_stage"] = deepcopy(FINAL_STAGE_SCHEMA)
        result["required"].append("final_policy_stage")
    explicit = deepcopy(result)
    explicit["properties"]["press_preparation_arms"] = deepcopy(
        PRESS_PREPARATION_ARMS_SCHEMA
    )
    explicit["required"].append("press_preparation_arms")
    variants = [result, explicit]
    for base in list(variants):
        framed = deepcopy(base)
        framed["properties"]["loading_directions"] = deepcopy(LOADING_DIRECTIONS_SCHEMA)
        framed["required"].append("loading_directions")
        variants.append(framed)
    return dict(anyOf=variants)


def offered(session):
    from .press_routine import enabled

    if (
        not enabled(session)
        or session.owner != "system0"
        or session.awaiting_successor is not None
        or session.task_completion_review is not None
    ):
        return None
    scope = session._mixed_grasp_scope()
    if not scope or set(scope["goals"].values()) != {"press"}:
        return None
    proposal = session._pending_transition()
    try:
        session._validate_provider_candidate(
            proposal,
            session._condition_summary(),
            memory_version=session.memory_version,
        )
        if session._is_terminal_candidate(proposal["candidate_subtask"]):
            return None
    except ValueError:
        return None
    return proposal


def prepare(session, response):
    choice = response.get("after_press_successor")
    if choice is None:
        return None
    proposal = offered(session)
    packet = session.packet
    if (
        response["mode"] not in ("approve", "edit", "eef")
        or response.get("press_low_decision") not in ("visual_confirmed", "deepen")
        or not (packet.get("press_review") or {}).get("low_point")
        or response["request_id"] != session.request_id
        or session.request_id in session._resolved_request_ids
        or packet["step_id"] != int(session.task.take_action_cnt)
        or not proposal
        or proposal != packet.get("pending_transition")
        or session.memory_version != packet["memory_version"]
        or session._semantic_identity(session._condition_summary())
        != session._semantic_identity(packet["system05"])
    ):
        raise ValueError(
            "Conditional successor requires the unresolved current loaded-low review and exact visible proposal"
        )
    from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape

    validate_shape(
        choice, schema(proposal["proposal_id"], classify="final_policy_stage" in choice)
    )
    if not choice["reason"].strip() or len(set(choice["press_arms"])) != len(
        choice["press_arms"]
    ):
        raise ValueError(
            "Explicit successor reason and distinct successor press arms required"
        )
    preparation = choice.get("press_preparation_arms", choice["press_arms"])
    if (
        len(set(preparation)) != len(preparation)
        or preparation
        and not choice["press_arms"]
    ):
        raise ValueError(
            "Preparation requires distinct arms and a declared successor press"
        )
    from .interaction_geometry import validate_directions

    frames = validate_directions(choice.get("loading_directions", {}))
    if frames and not choice["press_arms"]:
        raise ValueError(
            "Successor loading directions require an intentional interaction"
        )
    session._check_evidence(response["evidence"])
    active = session._condition_summary()
    record = dict(
        status="prepared",
        request_id=response["request_id"],
        at_step=int(session.task.take_action_cnt),
        expected_end=int(session.task.take_action_cnt) + response["steps"],
        source="conditional_press_successor",
        proposal=deepcopy(proposal),
        active=session._semantic_identity(active),
        memory_version=session.memory_version,
        semantic_version=session.semantic_version,
        owner_epoch=session.owner_epoch,
        choice=deepcopy(choice),
        evidence=deepcopy(response["evidence"]),
        action_proposal_id=response["proposal_id"],
        completed_subtasks=list(active["approved_completed_subtasks"])
        + [active["current_subtask"]],
    )
    records = getattr(session, "_press_after_motion_transactions", [])
    session._press_after_motion_transactions = records
    records.append(record)
    save(session)
    return record


def save(session):
    write_json(
        session.output / "press_after_motion_transactions.json",
        session._press_after_motion_transactions,
    )


def compatible_event(event, proposal_id):
    if not event:
        return True
    allowed = {
        "SYSTEM0_PREFIX_REPLANNED_REVIEW",
        "SYSTEM0_EDIT_RESULT_REVIEW",
        "SUBTASK_SUBMISSION_REVIEW",
        "INTERACTION_MIX_REVIEW",
    }
    if event.get("type") not in allowed:
        return False
    if (
        event.get("type") == "SUBTASK_SUBMISSION_REVIEW"
        and (event.get("evidence") or {}).get("proposal_id") != proposal_id
    ):
        return False
    if any(t not in allowed for t in event.get("combined_trigger_reasons", [])):
        return False
    closure = event.get("closure_evidence")
    if closure and (
        set(closure) - {"entry_step_id", "goals", "fresh_candidate"}
        or set((closure.get("goals") or {}).values()) != {"press"}
    ):
        return False
    if event.get("type") == "INTERACTION_MIX_REVIEW":
        evidence = event.get("evidence") or {}
        if set(evidence) - {"entry_step_id", "goals", "fresh_candidate"} or set(
            (evidence.get("goals") or {}).values()
        ) != {"press"}:
            return False
    return all(
        compatible_event(e, proposal_id) for e in event.get("additional_events", [])
    )


def invalid_reason(session, record, reply):
    from .press_lowpoint import confirmed

    if reply.get("result") is not None or session._terminal():
        return "native_episode_ended"
    if (
        session.owner != "system0"
        or session.owner_epoch != record["owner_epoch"]
        or session.semantic_version != record["semantic_version"]
        or session.memory_version != record["memory_version"]
        or session._semantic_identity(session._condition_summary()) != record["active"]
        or session._pending_transition() != record["proposal"]
    ):
        return "owner_memory_occurrence_or_proposal_changed"
    if record["request_id"] not in session._resolved_request_ids:
        return "motion_not_acknowledged"
    if int(session.task.take_action_cnt) != record["expected_end"]:
        return "selected_motion_interrupted"
    receipt = confirmed(session)
    if not receipt or not receipt["retreated"]:
        return "effect_or_actual_retreat_missing"
    rows = [
        r
        for r in session._experience
        if record["at_step"] < r["after_step_id"] <= record["expected_end"]
    ]
    if len(rows) != record["expected_end"] - record["at_step"]:
        return "ack_history_incomplete"
    if any(
        (r.get("controller_status") or {}).get("tracking_ok") is False for r in rows
    ):
        return "controller_tracking_failed"
    if not compatible_event(session.current_event, record["proposal"]["proposal_id"]):
        return "independent_event"
    scope = session._mixed_grasp_scope()
    if not scope or set(scope["goals"].values()) != {"press"}:
        return "interaction_scope_changed"
    return None


def finish(session, response, record, reply):
    if record is None:
        return reply
    reason = invalid_reason(session, record, reply)
    drained = False
    if not reason:
        drained = True
        if not session._discarded_prepared_observation:
            session._ingest_before_external_action()
        session._sync_semantic_source_history()
        session.model._collect_completed_progress()
        reason = invalid_reason(session, record, reply)
        # Drained numeric samples can reveal an independent anomaly before commit.
        anomaly = session._progress_event() if not reason else None
        if anomaly:
            reason = "new_progress_anomaly"
    if reason:
        record.update(
            status="not_committed",
            invalidation=reason,
            finished_step=int(session.task.take_action_cnt),
        )
        save(session)
        if reason == "new_progress_anomaly":
            session._next_event = anomaly
            return dict(
                result=None,
                packet=session.publish("conditional_commit_progress_anomaly"),
            )
        if drained:
            session._next_event = dict(
                type="CONDITIONAL_PRESS_INVALIDATED",
                layer="SUBTASK",
                blocking=True,
                evidence=dict(reason=reason, source_request_id=record["request_id"]),
            )
            return dict(
                result=None,
                packet=session.publish(
                    "conditional_press_invalidated_after_history_drain"
                ),
            )
        return reply
    return commit(session, response, record)


def commit(session, response, record):
    from .press_lowpoint import confirmed
    from .stage_journal import record as journal

    receipt = confirmed(session)
    evidence = dict(
        record["evidence"],
        entire_subtask_complete=True,
        reason=record["choice"]["reason"],
        press_confirmation=deepcopy(receipt),
        conditional_source_request_id=record["request_id"],
        requirements=[
            dict(
                description="Actor-approved remaining requirements, confirmed press and actual retreat",
                satisfied=True,
            )
        ],
    )
    proposal = record["proposal"]
    completed = record["completed_subtasks"]
    previous_finish = getattr(session, "_policy_finish", None)
    previous_version = session.memory_version
    state_keys = (
        "_mixed_grasp",
        "_press_profile",
        "_hybrid_active",
        "_contact_monitor",
        "_grasp_continuation",
        "_contact_review_after_prefix",
        "_active_action_review",
        "_press_action_context",
        "mixed_grasp_events",
    )
    saved = {key: deepcopy(getattr(session, key)) for key in state_keys}
    acceptance = dict(
        source="conditional_press_successor",
        status="prepared",
        request_id=record["request_id"],
        at_step=int(session.task.take_action_cnt),
        proposal=deepcopy(proposal),
        from_committed_idx=record["active"]["committed_idx"],
        to_committed_idx=proposal["to_committed_idx"],
        current_subtask=proposal["candidate_subtask"],
        completed_subtasks=completed,
        memory_version=previous_version + 1,
        evidence=evidence,
        language_queries=0,
    )
    session.transition_acceptances.append(acceptance)
    session._accepting_transition = dict(
        proposal=proposal, active=record["active"], record=acceptance
    )
    session.memory_version += 1
    try:
        session._discard_system0_suffix()
        # Effect/retreat were checked before commit. Archive the original assessment
        # without rewriting uncertainty into an actor-authored success statement.
        session._close_interaction(
            dict(response, evidence=evidence), (set(), [], set(), {})
        )
        condition = session._apply_semantic_state(
            next_text=proposal["candidate_subtask"], completed=completed, advance=True
        )
        journal(session, condition, evidence)
        session.owner_epoch += 1
        if "final_policy_stage" in record["choice"]:
            session._classify_policy_finish(
                session._operation_goal(), record["choice"]["final_policy_stage"]
            )
        session._press_profile = dict(
            goal=session._operation_goal(),
            arms=tuple(record["choice"]["press_arms"]),
            preparation_arms=tuple(
                record["choice"].get(
                    "press_preparation_arms", record["choice"]["press_arms"]
                )
            ),
            entry_step_id=int(session.task.take_action_cnt),
            outcome_verified=False,
        )
        # The actor already authorized this successor after an actual press and
        # withdrawal. Only a repeat with the same label and acting hands qualifies.
        if (
            receipt
            and receipt.get("retreated")
            and record["active"]["current_subtask"] == proposal["candidate_subtask"]
            and set(receipt["arms"]) == set(session._press_profile["arms"])
            and receipt["arms"]
        ):
            session._press_profile["repeat_press_binding"] = (
                session._condition_summary()["instance_id"],
                session.owner_epoch,
                session.semantic_version,
                session.memory_version,
            )
        if record["choice"].get("loading_directions"):
            from .interaction_geometry import validate_directions

            session._press_profile["loading_directions"] = validate_directions(
                record["choice"]["loading_directions"]
            )
        session._press_continuation = None
        session._press_completion_receipt = None
        record.update(
            status="committed", committed_step=int(session.task.take_action_cnt)
        )
        session.history[-1]["result"] = dict(
            session.history[-1].get("result") or {},
            conditional_successor=deepcopy(record),
        )
        write_json(session.output / "history.json", session.history)
        session._replan_from_ingested_observation(condition)
    finally:
        session._accepting_transition = None
        actual = session._condition_summary()
        committed = (
            actual["committed_idx"] == proposal["to_committed_idx"]
            and actual["current_subtask"] == proposal["candidate_subtask"]
            and actual["approved_completed_subtasks"] == completed
        )
        acceptance["status"] = "committed" if committed else "not_committed"
        if committed:
            record.update(
                status="committed", committed_step=int(session.task.take_action_cnt)
            )
        if not committed:
            session._policy_finish = previous_finish
            session.memory_version = previous_version
            for key, value in saved.items():
                setattr(session, key, value)
            write_json(
                session.output / "mixed_control_events.json", session.mixed_grasp_events
            )
            record["status"] = "not_committed"
        save(session)
        write_json(
            session.output / "transition_acceptances.json",
            session.transition_acceptances,
        )
    public = dict(
        mode="resume_after_conditional_press_commit",
        request_id=record["request_id"],
        reason="Resume the exact successor authorized in the completed press review",
    )
    # Host continuation only; no fake second model decision or consumed-request replay.
    return session._record_policy_segment(
        "SYSTEM0_POLICY",
        public,
        lambda: session._run_system0_interval(
            reason=public["reason"],
            prior=dict(
                type="CONDITIONAL_PRESS_COMMIT", layer="SUBTASK", blocking=False
            ),
        ),
    )


def abort(session, record):
    if record is not None and record["status"] == "prepared":
        record.update(
            status="not_committed",
            invalidation="motion_or_host_error",
            finished_step=int(session.task.take_action_cnt),
        )
        save(session)
