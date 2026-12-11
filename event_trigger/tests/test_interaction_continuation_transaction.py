"""A premature successor cannot silently swallow an explicitly reviewed lift."""

from copy import deepcopy
import pytest
from support import mixed_response, composition
from test_combined_semantic_review import ready, decide
from test_successor_recurrence import transaction
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


def continuation(s):
    response = mixed_response(s, "eef", 2)
    d = {k: response[k] for k in ("mode", "reason", "steps", "target", "assessment")}
    d.update(interaction_outcome=dict(release_outcomes={"left": "released"}))
    d["assessment"]["task_progress"]["remaining"] = [
        "Complete the intended continuation"
    ]
    return d


def test_combined_rejection_executes_once_without_semantic_or_provider_mutation():
    with transaction(successor="task_completed") as (s, t):
        ready(s, t, terminal=True)
        proposal = deepcopy(s._pending_transition())
        active = deepcopy(s._condition_summary())
        before = s.task.take_action_cnt
        d = continuation(s)
        d["rejected_successor_id"] = proposal["proposal_id"]
        decide(t, **d)
        assert s.task.take_action_cnt == before + 2
        assert s._pending_transition() == proposal
        assert s._condition_summary() == active
        assert not s.finished and s.model.conditioner.successor_calls == []
        assert any(
            e["event"] == "successor_rejected_for_continuation"
            for e in s.mixed_grasp_events
        )


def test_no_explicit_rejection_retains_unexecuted_requirement_without_motion():
    with transaction(successor="task_completed") as (s, t):
        ready(s, t, terminal=True)
        before = s.task.take_action_cnt
        decide(t, **continuation(s))
        assert s.task.take_action_cnt == before
        assert t.request["unexecuted_continuation"]["steps"] == 2
        assert t.request["unexecuted_continuation"]["remaining"]["remaining"] == [
            "Complete the intended continuation"
        ]
        assert not s.finished


def test_independent_progress_event_still_blocks_rejected_successor_continuation():
    with transaction(successor="task_completed") as (s, t):
        ready(s, t, terminal=True)
        before = s.task.take_action_cnt
        s.current_event.setdefault("additional_events", []).append(
            dict(type="PROGRESS_ANOMALY", layer="SUBTASK", blocking=True, evidence={})
        )
        d = continuation(s)
        d["rejected_successor_id"] = s._pending_transition()["proposal_id"]
        decide(t, **d)
        assert s.task.take_action_cnt == before
        assert s.current_event["type"] == "PROGRESS_ANOMALY"


def test_stale_rejection_changes_no_interaction_or_actions():
    with transaction(successor="task_completed") as (s, t):
        ready(s, t, terminal=True)
        before = s.task.take_action_cnt
        scope = deepcopy(s._mixed_grasp)
        d = continuation(s)
        d["rejected_successor_id"] = "old-proposal"
        with pytest.raises(ValueError):
            decide(t, **d)
        assert s._mixed_grasp == scope and s.task.take_action_cnt == before


def test_strict_schema_never_offers_rejection_without_combined_outcome():
    with transaction(successor="task_completed") as (s, t):
        ready(s, t, terminal=True)
        ticket = DecisionTicket(t.request, composition().tool_specs(hybrid_direct=True))
        assert "rejected_successor_id" in ticket.branches["eef"]["properties"]
        # Runtime also rejects hand-written non-combined rejections.
        d = continuation(s)
        del d["interaction_outcome"]
        d["rejected_successor_id"] = s._pending_transition()["proposal_id"]
        with pytest.raises(composition().InputError):
            decide(t, **d)


def test_acquired_hold_and_further_lift_share_one_transaction():
    from support import assessment

    with transaction(successor="task_completed") as (s, t):
        ready(s, t, terminal=True)
        s._mixed_grasp.update(arms=["left"], goals={"left": "acquire"})
        s.task.ownrobot.state[6] = 0.0
        s.native.last_obs = s.native.observation()
        t._packet(
            dict(
                result=None,
                packet=s.publish("Measured grasp, unfinished intended lift"),
            )
        )
        d = continuation(s)
        d["interaction_outcome"] = dict(acquired_arms=["left"])
        d["assessment"] = assessment(corrective=True, step=s.task.take_action_cnt)
        d["assessment"]["task_progress"]["remaining"] = [
            "Raise the retained target farther"
        ]
        # Intent is explicitly unsuitable for the lift so ordinary EEF gate applies.
        d["assessment"]["intent_status"] = "misaligned"
        d["target"]["left"]["gripper_closed"] = True
        d["target"]["left"]["position"][2] += 0.005
        d["rejected_successor_id"] = s._pending_transition()["proposal_id"]
        before = s.task.take_action_cnt
        decide(t, **d)
        assert s.task.take_action_cnt == before + 2 and "left" in s._acquired_grasp_arms
        assert not s.finished and not s.model.conditioner.successor_calls
