"""Terminal verification retains actual prior-outcome gates without future motion."""

from copy import deepcopy
import pytest
from test_combined_semantic_review import ready, decide
from test_successor_recurrence import transaction, snapshot
from support import composition


def without_future(s, tools):
    decision = ready(s, tools, terminal=True)
    s.packet["system0_proposal"] = None
    tools.request["system0_proposal"] = None
    s._action_review_snapshot = None
    return decision


def test_terminal_without_candidate_checks_old_outcome_and_finishes_without_motion():
    with transaction() as (s, tools):
        decision = without_future(s, tools)
        before = (
            s.task.take_action_cnt,
            s.task.scene.physics_steps,
            s.model.inference_count,
        )
        packet = decide(tools, **decision)
        assert packet["rollout_finished"] and s.finished
        assert tools.result["agent_approved_task_complete"]
        assert tools.result["native_success"] is False
        assert (
            s.task.take_action_cnt,
            s.task.scene.physics_steps,
            s.model.inference_count,
        ) == before
        assert s._mixed_grasp_scope() is None


@pytest.mark.parametrize(
    "damage",
    [
        "missing_outcome",
        "uncertain",
        "missing_assessment_field",
        "incomplete_stage",
        "incomplete_task",
        "unobserved_release",
        "stale_semantic_proposal",
    ],
)
def test_absent_next_candidate_does_not_weaken_previous_completion(damage):
    with transaction() as (s, tools):
        decision = without_future(s, tools)
        if damage == "missing_outcome":
            decision.pop("release_outcomes")
        elif damage == "uncertain":
            decision["assessment"]["execution_status"] = "uncertain"
        elif damage == "missing_assessment_field":
            decision["assessment"].pop("execution_evidence")
        elif damage == "incomplete_stage":
            decision["entire_subtask_complete"] = False
        elif damage == "incomplete_task":
            decision["entire_task_complete"] = False
        elif damage == "unobserved_release":
            s._mixed_grasp["release_opening_observed"] = {}
        else:
            s.model.conditioner.pending_transition["proposal_id"] = (
                "unreviewed-replacement"
            )
        before = snapshot(s)
        scope = deepcopy(s._mixed_grasp)
        with pytest.raises(composition().InputError):
            decide(tools, **decision)
        assert snapshot(s) == before and s._mixed_grasp == scope
        assert not s.finished
        assert not s.task_completion_review
