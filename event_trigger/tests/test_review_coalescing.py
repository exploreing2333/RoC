from copy import deepcopy
from types import SimpleNamespace
import pytest

from event_trigger.engine.progress_coalescing import coalesce
from event_trigger.engine.event_supervisor import ThreeEventDirectSession
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    validate_shape,
)
from event_trigger.policy_agent.robodojo.io import InputError
from event_trigger.launcher.contract_view import compile_contract, decode_contract, expanded
from event_trigger.interaction_intent import requests_press_intent
from support import composition, assessment
from test_combined_semantic_review import ready
from test_successor_recurrence import transaction
from test_progress_stride_events import monitor, observe, feed


def approved(tmp_path):
    state = dict(committed_idx=3, current_subtask="Recover the required relation")
    return SimpleNamespace(
        output=tmp_path,
        owner="system0",
        owner_epoch=2,
        semantic_version=4,
        _chunk_serial=9,
        task=SimpleNamespace(take_action_cnt=110),
        model=SimpleNamespace(progress_stride=2),
        _trend_raw=[0.2] * 55,
        _condition_summary=lambda: deepcopy(state),
        _pending_system0_prefix=dict(
            start_step=100, requested_steps=24, source_chunk_serial=9
        ),
        _mixed_response=dict(
            mode="approve",
            steps=24,
            request_id="r",
            proposal_id="p",
            assessment=dict(execution_status="failed", intent_status="aligned"),
        ),
        packet=dict(
            step_id=100,
            request_id="r",
            owner_epoch=2,
            semantic_version=4,
            system05=state,
            system0_proposal=dict(proposal_id="p"),
            supervisor_event=dict(
                type="PROGRESS_STAGNATION_REVIEW",
                evidence=dict(
                    source_obs_id=98,
                    smooth_progress=0.20,
                    drawdown=0.075,
                    progress_span=0.075,
                ),
            ),
        ),
    )


def check(s, name="PROGRESS_DECLINE", progress=0.18, drawdown=0.105, span=0.08):
    return coalesce(s, name, 108, progress, drawdown, span)


def test_same_assessed_prefix_can_coalesce_related_alarm_until_exact_endpoint(tmp_path):
    s = approved(tmp_path)
    before = deepcopy(s.packet)
    assert check(s)
    assert check(s)
    assert len(s._coalesced_progress_reviews) == 1
    assert s.packet == before
    assert (tmp_path / "coalesced_progress_reviews.json").exists()
    s.task.take_action_cnt = 124
    assert not check(s)


@pytest.mark.parametrize(
    "change",
    [
        "start",
        "end",
        "new_chunk",
        "new_owner",
        "new_semantics",
        "new_goal",
        "new_candidate",
        "new_request",
        "wrong_steps",
        "ordinary_delegation",
        "uncertain",
        "misaligned",
        "sample_gap",
        "no_progress_review",
    ],
)
def test_coalescing_never_borrows_permission_across_a_boundary(tmp_path, change):
    s = approved(tmp_path)
    if change == "start":
        s.task.take_action_cnt = 100
    elif change == "end":
        s.task.take_action_cnt = 125
    elif change == "new_chunk":
        s._chunk_serial += 1
    elif change == "new_owner":
        s.owner_epoch += 1
    elif change == "new_semantics":
        s.semantic_version += 1
    elif change == "new_goal":
        s._condition_summary = lambda: dict(committed_idx=4, current_subtask="New goal")
    elif change == "new_candidate":
        s._mixed_response["proposal_id"] = "other"
    elif change == "new_request":
        s._mixed_response["request_id"] = "other"
    elif change == "wrong_steps":
        s._mixed_response["steps"] = 32
    elif change == "ordinary_delegation":
        s._mixed_response.pop("steps")
    elif change == "uncertain":
        s._mixed_response["assessment"]["execution_status"] = "uncertain"
    elif change == "misaligned":
        s._mixed_response["assessment"]["intent_status"] = "misaligned"
    elif change == "sample_gap":
        s._trend_raw = [0.2] * 3
    elif change == "no_progress_review":
        s.packet["supervisor_event"]["type"] = "INTERACTION_MIX_REVIEW"
    assert not check(s)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(progress=0.149),
        dict(drawdown=0.126),
        dict(span=0.176),
        dict(name="PROGRESS_OSCILLATION"),
        dict(name="STARTUP_LOW"),
        dict(name="HIGH_NO_TRANSITION"),
    ],
)
def test_new_or_worsening_evidence_still_interrupts(tmp_path, kwargs):
    assert not check(approved(tmp_path), **kwargs)


def test_recorded_ranking_1179_to_1191_is_real_further_decline(tmp_path):
    s = approved(tmp_path)
    s.packet["supervisor_event"]["evidence"].update(
        smooth_progress=0.176647, drawdown=0.063444, progress_span=0.063444
    )
    assert not check(s, progress=0.1226235, drawdown=0.1174675, span=0.120762)


def test_numeric_monitor_keeps_pending_alarm_and_independent_event_scan(tmp_path):
    s = monitor(2)
    feed(s, range(0, 108, 2), 0.22)
    configured = approved(tmp_path)
    for key in (
        "output",
        "owner",
        "owner_epoch",
        "task",
        "packet",
        "_mixed_response",
        "_pending_system0_prefix",
    ):
        setattr(s, key, getattr(configured, key))
    s.semantic_version = 0
    s._chunk_serial = 9
    s.packet.update(semantic_version=0, system05=s._condition_summary())
    # An unresolved same-family alarm must not get latched merely by coalescing.
    s._trend_latched.clear()
    s._trend_review_evidence = {}
    assert observe(s, 108, 0.22) is None
    assert "PROGRESS_STAGNATION" not in s._trend_latched
    s.task.take_action_cnt = 124
    event = observe(s, 110, 0.22)
    assert event["type"] == "PROGRESS_STAGNATION_REVIEW"
    # A suppressed progress event never hides an independent semantic/contact cue.
    s.model.pending_actions = [object()]
    s._submission_event = lambda: dict(type="SUBTASK_SUBMISSION_REVIEW", evidence={})
    s._operation_event = lambda: dict(
        type="PRE_GRASP_REVIEW", evidence={"closures": ["left"]}
    )
    s._progress_event = lambda: None
    event = ThreeEventDirectSession._fresh_pre_action_event(s)
    assert event["type"] == "SUBTASK_SUBMISSION_REVIEW"
    assert event["closure_evidence"] == {"closures": ["left"]}


def test_outcome_constraints_match_host_without_repeating_entire_schema():
    with transaction() as (session, tools):
        ready(session, tools)
        packet = tools.request
        ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        decision = dict(
            mode="approve",
            steps=1,
            reason="Continue aligned recovery",
            assessment=assessment(step=1),
        )
        if requests_press_intent(packet, "approve"):
            decision["press_arms"] = []
        decision["assessment"]["execution_status"] = "failed"
        ticket.bind(decision, packet)
        validate_shape(dict(decision=decision), ticket.schema)
        bad = dict(
            decision, interaction_outcome={"release_outcomes": {"left": "released"}}
        )
        with pytest.raises(InputError):
            ticket.bind(bad, packet)
        with pytest.raises(InputError):
            validate_shape(dict(decision=bad), ticket.schema)
        good = deepcopy(bad)
        good["assessment"]["execution_status"] = "progressing"
        ticket.bind(good, packet)
        validate_shape(dict(decision=good), ticket.schema)
        contract, types, native = compile_contract(ticket.schema)
        assert decode_contract(contract, types) == expanded(ticket.schema) == native
        # Conditional status changes use field overrides, not full alternatives.
        assert "forms" in contract["modes"]["approve"]
        assert "alternatives" not in contract["modes"]["approve"]
