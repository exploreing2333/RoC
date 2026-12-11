"""Fewer calls must preserve physical evidence and semantic transactions."""

from copy import deepcopy
import pytest
from event_trigger.engine.press_intent import receipt_candidates
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from support import composition
from test_combined_semantic_review import ready, decide
from test_successor_recurrence import (
    transaction,
    snapshot,
    act,
    complete_response,
    PRESS,
)
from test_successor_correction import choose
from test_reviewed_progress_reference import reviewed
from event_trigger.engine.progress_reference import acknowledge
from test_progress_stride_events import observe, feed


def test_completed_interaction_and_successor_query_are_one_zero_motion_transaction():
    with transaction() as (s, tools):
        d = ready(s, tools)
        d["mode"] = "complete_subtask"
        d.pop("press_arms")
        before = s.task.take_action_cnt
        prior = deepcopy(s._condition_summary())
        result = decide(tools, **d)
        assert s.task.take_action_cnt == before and s._mixed_grasp is None
        assert s._condition_summary() == prior
        assert len(s.model.conditioner.successor_calls) == 1
        assert s.awaiting_successor["completed"] == d["completed"]
        assert result["successor_after_completion"]["query_attempts"] == 1
        assert (
            sum(e["event"] == "interaction_handback" for e in s.mixed_grasp_events) == 1
        )


@pytest.mark.parametrize(
    "bad", ["missing_release", "false_requirement", "uncertain", "stale_memory"]
)
def test_combined_query_cannot_close_invalid_interaction(bad):
    with transaction() as (s, tools):
        d = ready(s, tools)
        d["mode"] = "complete_subtask"
        d.pop("press_arms")
        if bad == "missing_release":
            s._mixed_grasp["release_opening_observed"] = {}
        elif bad == "false_requirement":
            d["requirements"][0]["satisfied"] = False
        elif bad == "uncertain":
            d["assessment"]["execution_status"] = "uncertain"
        else:
            d["completed"] = []
        before = snapshot(s)
        scope = deepcopy(s._mixed_grasp)
        with pytest.raises(composition().InputError):
            decide(tools, **d)
        assert snapshot(s) == before and s._mixed_grasp == scope


def test_changed_successor_still_requires_review_and_stale_rejection_does_not_reuse():
    with transaction() as (s, tools):
        act(tools, complete_response(s))
        s.model.conditioner.successor_text = PRESS
        choose(
            tools,
            mode="retry_successor",
            reason="The first proposed goal is unsuitable",
        )
        assert len(s.model.conditioner.successor_calls) == 2
        assert not s.awaiting_successor.get("reused_rejections")
        assert "handoff" in tools.request["allowed_decisions"]
        rejection = s.awaiting_successor["rejected_candidates"][0]
        s.awaiting_successor["proposal"].update(
            candidate_subtask=rejection["content"]["candidate_subtask"]
        )
        s.owner_epoch += 1
        assert not s._successor_was_rejected(s.awaiting_successor)


def test_early_visible_effect_can_precede_low_but_requires_same_stroke_retreat():
    heights = [0.10, 0.08, 0.06, 0.061]
    rows = []
    for i, z in enumerate(heights[1:], 1):
        rows.append(
            dict(
                after_step_id=i,
                before_eef={
                    a: dict(position=[0, 0, heights[i - 1] if a == "left" else 0.2])
                    for a in ["left", "right"]
                },
                after_eef={
                    a: dict(position=[0, 0, z if a == "left" else 0.2])
                    for a in ["left", "right"]
                },
            )
        )
    assert receipt_candidates(rows, 0, 2) == {"left": set(), "right": set()}
    assert receipt_candidates(rows, 0, 3) == {"left": {1, 2}, "right": set()}
    assert receipt_candidates(rows, 2, 3) == {"left": set(), "right": set()}


@pytest.mark.parametrize(
    "ack,values",
    [
        (
            387,
            [
                0.980991,
                0.754887,
                0.720574,
                0.979906,
                0.979184,
                0.053835,
                0.056092,
                0.041017,
                0.033707,
                0.041385,
                0.037062,
            ],
        ),
        (
            477,
            [
                0.442763,
                0.992937,
                0.985923,
                0.032853,
                0.069817,
                0.024643,
                0.012503,
                0.019903,
                0.01136,
                0.026643,
            ],
        ),
    ],
)
def test_recorded_continuing_false_peak_never_becomes_a_new_reference(ack, values):
    s = reviewed(ack)
    feed(s, range(0, ack + 1, 2), 0.4)
    acknowledge(s)
    alarms = [observe(s, ack + 1 + 2 * i, v) for i, v in enumerate(values)]
    assert not any(e and e["type"] == "PROGRESS_DECLINE_REVIEW" for e in alarms)
    # Once settled, a distinct stable rise then real drop still raises decline.
    start = ack + 1 + 2 * len(values)
    feed(s, range(start, start + 24, 2), 0.5)
    alarms = feed(s, range(start + 24, start + 48, 2), 0.1)
    assert any(e["type"] == "PROGRESS_DECLINE_REVIEW" for e in alarms)


def test_new_proposal_and_missing_source_cadence_cannot_reuse_old_reference():
    s = reviewed(41)
    feed(s, range(0, 42, 2), 0.8)
    acknowledge(s)
    feed(s, range(42, 60, 2), 0.5)
    observe(s, 64, 0.3)
    assert not s._decline_reference["baseline_ready"]
    s._pending_transition = lambda: dict(proposal_id="new")
    observe(s, 66, 0.3)
    assert s._decline_reference is None


@pytest.mark.parametrize("changed", [False, True])
def test_completion_carries_explicit_pending_rejection_without_an_extra_model_turn(
    changed,
):
    with transaction() as (s, tools):
        a = s._condition_summary()
        bad = s.model.conditioner.successor_text
        pending = dict(
            schema="monitor.transition_candidate.v1",
            proposal_id="early-wrong",
            from_committed_idx=a["committed_idx"],
            to_committed_idx=a["committed_idx"] + 1,
            from_subtask=a["current_subtask"],
            candidate_subtask=bad,
            memory_update=a["current_subtask"],
        )
        s.model.conditioner.pending_transition = pending
        tools._packet(
            dict(
                result=None,
                packet=s.publish("Complete stage and reject visible successor"),
            )
        )
        if changed:
            s.model.conditioner.successor_text = PRESS
        response = complete_response(s)
        response["rejected_successor_id"] = "early-wrong"
        reviews = len(s.reviews)
        ack = s.task.take_action_cnt
        act(tools, response)
        assert s.task.take_action_cnt == ack and len(s.reviews) == reviews + 1
        assert len(s.model.conditioner.successor_calls) == (1 if changed else 3)
        if changed:
            assert "handoff" in tools.request["allowed_decisions"]
            assert not s.awaiting_successor.get("reused_rejections")
        else:
            assert "correct_successor" in tools.request["allowed_decisions"]
            assert "handoff" not in tools.request["allowed_decisions"]
            assert len(s.awaiting_successor["reused_rejections"]) == 2


def test_stale_completion_rejection_cannot_clear_pending_or_complete_stage():
    with transaction() as (s, tools):
        s.model.conditioner.pending_transition = dict(proposal_id="current")
        tools._packet(
            dict(result=None, packet=s.publish("Visible current pending proposal"))
        )
        response = complete_response(s)
        response["rejected_successor_id"] = "stale"
        before = snapshot(s)
        with pytest.raises(composition().InputError):
            act(tools, response)
        assert snapshot(s) == before
