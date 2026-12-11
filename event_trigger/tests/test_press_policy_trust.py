"""Unverified policy advancement must commit honestly without executing a press."""

from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from support import composed_tools_double, composition, assessment
from test_press_transaction import unloaded
from test_successor_recurrence import snapshot
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.io import InputError
from event_trigger.engine.press_policy_trust import MODE, MARKERS
from event_trigger.engine.event_supervisor import ThreeEventDirectSession
from event_trigger.launcher import stage_memory


def pending(s, candidate=None):
    del s.publish
    active = s._condition_summary()
    proposal = dict(
        schema="monitor.transition_candidate.v1",
        proposal_id="trusted-successor",
        from_committed_idx=active["committed_idx"],
        to_committed_idx=active["committed_idx"] + 1,
        from_subtask=active["current_subtask"],
        candidate_subtask=candidate or active["current_subtask"],
        same_text_event_allowed=True,
        memory_update=active["current_subtask"],
        memory_version=s.memory_version,
        completed_input=active["approved_completed_subtasks"]
        + [active["current_subtask"]],
    )
    s.model.conditioner.pending_transition = proposal
    s._next_event = s._submission_event()
    s.publish("Synthetic unverified press and valid same-label successor")
    tools = composed_tools_double(s)
    decision = dict(
        mode=MODE,
        reason="Trust the suitable policy successor; the press effect remains unverified.",
        completed=proposal["completed_input"],
        press_arms=["left"],
        final_policy_stage=False,
        assessment=assessment(step=2),
    )
    decision["assessment"].update(
        execution_status="uncertain",
        intent_status="aligned",
        execution_evidence="Actual descent and retreat are recorded; target effect remains uncertain.",
        expected_next_intent="Continue with the proposed next occurrence.",
        predicted_next_intent="The proposed next occurrence is consistent with the instruction.",
    )
    return tools, decision


def bind(tools, decision):
    return DecisionTicket(
        tools.request, composition().tool_specs(hybrid_direct=True)
    ).bind(decision, tools.request)


def test_explicit_occurrence_reference_matches_ordered_trusted_transition(unloaded):
    from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape

    tools, decision = pending(unloaded)
    ticket = DecisionTicket(tools.request, composition().tool_specs(hybrid_direct=True))
    short = dict(decision, completed="append_current")
    validate_shape({"decision": short}, ticket.schema)
    assert ticket.bind(short, tools.request) == ticket.bind(decision, tools.request)
    wrong = dict(short, completed="append_next")
    with pytest.raises((ValueError, InputError)):
        ticket.bind(wrong, tools.request)


def submit(s, tools, response):
    delegate = s.run_until_event

    def boundary(**kw):
        if (s.current_event or {}).get("type") == "SEMANTIC_COMMIT_HANDOFF":
            return dict(result=None, packet=s.packet)
        return delegate(**kw)

    with patch.object(s, "run_until_event", side_effect=boundary):
        return tools.act(str(tools.observation_path), response)


def test_trust_commits_same_label_once_with_no_motion_or_success_fact(
    unloaded, tmp_path
):
    s = unloaded
    tools, decision = pending(s)
    active = deepcopy(s._condition_summary())
    before = (s.task.take_action_cnt, s.task.scene.physics_steps)
    response = bind(tools, decision)
    assert all(response["evidence"][k] == v for k, v in MARKERS.items())
    submit(s, tools, response)
    assert (s.task.take_action_cnt, s.task.scene.physics_steps) == before
    assert s._condition_summary()["committed_idx"] == active["committed_idx"] + 1
    assert s._condition_summary()["instance_id"] != active["instance_id"]
    assert s._condition_summary()["current_subtask"] == active["current_subtask"]
    assert s._press_profile["outcome_verified"] is False
    assert s.owner == "system0" and s.takeover is None and not s.finished
    assert not s.model.conditioner.successor_calls
    assert s.transition_acceptances[-1]["status"] == "committed"
    assert s._policy_trust_response is None
    receipt = next(
        x for x in s.mixed_grasp_events if x["event"] == "interaction_handback"
    )
    assert receipt["press_actuation_steps"] == {}
    assert receipt["effect_status"] == "unverified"
    journal = json.loads((s.output / "stage_commits.json").read_text())
    assert "entire_subtask_complete" not in journal[-1]["evidence"]
    root = tmp_path / "memory_fixture"
    (root / "episode/rollout").mkdir(parents=True)
    (root / "episode/rollout/stage_commits.json").write_text(json.dumps(journal))
    (root / "config.json").write_text(json.dumps(dict(agent={})))
    cards = stage_memory.receipts(root)
    assert cards[0]["actor_verified_requirements"] == [] and cards[0]["unresolved"]
    assert stage_memory.publish(root)[0]["effect_status"] == "unverified"
    release = stage_memory.released(
        root, "worker-0", dict(event_id="event-0"), active["instance_id"]
    )
    assert release["window_done"] and release["outcome_verified"] is False
    with pytest.raises(InputError):
        submit(s, tools, response)


@pytest.mark.parametrize(
    "fault",
    [
        "failed",
        "misaligned",
        "fabricated_success",
        "stale",
        "release",
        "no_execution",
        "no_retreat",
        "provider_drain",
    ],
)
def test_invalid_trust_is_rejected_without_motion_or_commit(unloaded, fault):
    s = unloaded
    tools, decision = pending(s)
    response = bind(tools, decision)
    if fault == "failed":
        response["assessment"]["execution_status"] = "failed"
    elif fault == "misaligned":
        response["assessment"]["intent_status"] = "misaligned"
    elif fault == "fabricated_success":
        response["evidence"]["entire_subtask_complete"] = True
    elif fault == "stale":
        s.model.conditioner.pending_transition["proposal_id"] = "replacement"
    elif fault == "release":
        s._mixed_grasp["goals"]["right"] = "release"
    elif fault == "no_execution":
        s._mixed_grasp["entry_step_id"] = s.task.take_action_cnt
    elif fault == "no_retreat":
        s._press_cycles()["left"]["end"] = None
    if fault == "provider_drain":
        s.model._collect_completed_progress = lambda: (
            s.model.conditioner.pending_transition.update(proposal_id="replacement")
        )
    before = snapshot(s)
    scope, profile = deepcopy(s._mixed_grasp), deepcopy(s._press_profile)
    with pytest.raises(InputError):
        submit(s, tools, response)
    assert snapshot(s) == before
    assert s._mixed_grasp == scope and s._press_profile == profile
    assert not (s.output / "stage_commits.json").exists()


def test_terminal_never_offers_unverified_trust(unloaded):
    s = unloaded
    tools, decision = pending(s, "task_completed")
    assert MODE not in tools.request["allowed_decisions"]
    with pytest.raises(InputError):
        bind(tools, decision)


def test_raw_evidence_markers_do_not_authorize_advance(unloaded):
    s = unloaded
    tools, decision = pending(s)
    response = bind(tools, decision)
    before = snapshot(s)
    with pytest.raises(ValueError):
        s.accept_transition(
            **{
                k: response[k]
                for k in (
                    "request_id",
                    "reason",
                    "evidence",
                    "proposal_id",
                    "completed",
                )
            }
        )
    with pytest.raises(ValueError):
        ThreeEventDirectSession.repair_semantics(
            s,
            request_id=s.request_id,
            reason=response["reason"],
            evidence=response["evidence"],
            next_text="Another stage.",
            completed=response["completed"],
            advance=True,
        )
    assert snapshot(s) == before


@pytest.mark.parametrize(
    "field,value", [("execution_status", "failed"), ("intent_status", "uncertain")]
)
def test_current_actor_schema_disallows_failed_or_uncertain_successor(
    unloaded, field, value
):
    tools, decision = pending(unloaded)
    decision["assessment"][field] = value
    with pytest.raises(InputError):
        bind(tools, decision)


def test_current_contract_replay_changes_schema_without_altering_recorded_state(
    unloaded,
):
    import importlib.util
    from event_trigger.paths import PROJECT_ROOT
    from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape

    tools, decision = pending(unloaded)
    packet = deepcopy(tools.request)
    packet["allowed_decisions"].remove(MODE)
    before = deepcopy(packet)
    spec = importlib.util.spec_from_file_location(
        "current_replay", PROJECT_ROOT / "tools/replay_delegated_input.py"
    )
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    updated, schema = replay.current_contract(packet)
    assert packet == before
    assert MODE in updated["allowed_decisions"]
    updated["allowed_decisions"].remove(MODE)
    assert updated == before
    validate_shape(dict(decision=decision), schema)


def test_other_arm_cue_cannot_hide_a_still_loading_actual_attempt(unloaded):
    from event_trigger.engine.press_policy_trust import eligible

    tools, _ = pending(unloaded)
    packet = deepcopy(tools.request)
    packet["press_review"]["states"] = {"right": "loading"}
    packet["mixed_control"]["press_motion"] = {
        "left": dict(descended=True, retreated=True)
    }
    packet["mixed_control"]["press_stroke"]["arm"] = "right"
    assert not eligible(packet)
    packet["press_review"]["states"]["right"] = "unloaded"
    packet["mixed_control"]["press_motion"]["left"]["retreated"] = False
    assert eligible(packet), (
        "An unrelated preparation cue cannot replace actual reviewed stroke evidence"
    )


def test_actual_retreat_receipt_wins_over_stale_inferred_motion_flag(unloaded):
    s = unloaded
    s._mixed_grasp["press_motion"]["left"]["retreated"] = False
    tools, decision = pending(s)
    before = s.task.take_action_cnt
    submit(s, tools, bind(tools, decision))
    assert s.task.take_action_cnt == before
    assert s.transition_acceptances[-1]["status"] == "committed"


def test_public_retreat_marker_cannot_replace_missing_native_attempt(unloaded):
    s = unloaded
    tools, decision = pending(s)
    response = bind(tools, decision)
    s._press_profile["cycles"] = {}
    before = snapshot(s)
    with pytest.raises(InputError):
        submit(s, tools, response)
    assert snapshot(s) == before


def test_unobservable_contact_at_ordinary_provider_transition_commits_unverified(
    unloaded,
):
    s = unloaded
    s._mixed_grasp = None
    s._press_profile = None
    tools, decision = pending(s, "Move the next object.")
    assert not tools.request.get("mixed_control")
    assert MODE in tools.request["allowed_decisions"]
    response = bind(tools, decision)
    before = (s.task.take_action_cnt, s.task.scene.physics_steps)
    submit(s, tools, response)
    assert (s.task.take_action_cnt, s.task.scene.physics_steps) == before
    journal = json.loads((s.output / "stage_commits.json").read_text())
    assert journal[-1]["next_text"] == "Move the next object."
    assert journal[-1]["evidence"]["effect_status"] == "unverified"
    assert "entire_subtask_complete" not in journal[-1]["evidence"]
    assert not s.finished
