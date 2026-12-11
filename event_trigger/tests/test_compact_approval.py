"""Compact judgments execute the same exact prefix and preserve native gates."""

from copy import deepcopy
import pytest
from support import composition, session_double, tools_double, mixed_response
from event_trigger.policy_agent.robodojo.skill.compact_assessment import FIELDS
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    validate_shape,
)
from event_trigger.policy_agent.robodojo.robodojo_server.gate_assessment import (
    validate_assessment,
)


def prepare(path):
    composition()
    session = session_double(path)
    session._prepare_fresh_system0_proposal()
    session._next_event = session._operation_event()
    packet = session.publish("Synthetic candidate review")
    response = mixed_response(session, "approve", 3)
    response["assessment"] = {key: response["assessment"][key] for key in FIELDS}
    return session, packet, response


def test_compact_native_execution_preserves_prefix_and_no_completion(tmp_path):
    session, packet, response = prepare(str(tmp_path))
    original = deepcopy(response["assessment"])
    tools = tools_double(session)
    before = deepcopy(session._condition_summary())
    tools.act(str(tools.observation_path), response)
    assert session.task.take_action_cnt == 3
    assert (
        len(session.model.pending_actions) == 32
    )  # fresh candidate, old suffix discarded
    assert session.action_reviews[-1]["prediction"]["assessment"] == original
    assert "task_progress" not in session.action_reviews[-1]["prediction"]["assessment"]
    assert session._condition_summary()["committed_idx"] == before["committed_idx"]
    assert not session.completion_events


def test_motion_verdict_binds_exact_candidate_without_claiming_prior_effect(tmp_path):
    session, packet, _ = prepare(str(tmp_path))
    ticket = DecisionTicket(packet, composition().tool_specs("gpt_only"))
    decision = dict(mode="approve", steps=3)
    if "press_arms" in ticket.branches["approve"]["required"]:
        decision["press_arms"] = []
    validate_shape({"decision": decision}, ticket.schema)
    bound = ticket.bind(decision, packet)
    assert bound["proposal_id"] == packet["system0_proposal"]["proposal_id"]
    assert bound["assessment"]["execution_status"] == (
        "not_started" if packet["step_id"] == 0 else "uncertain"
    )
    assert bound["assessment"]["intent_status"] == "aligned"
    for change in (
        dict(steps=0),
        dict(steps=33),
        dict(mode="eef"),
        dict(interaction_outcome={}),
        dict(assessment={}),
        dict(mode="accept_transition"),
    ):
        with pytest.raises(composition().InputError):
            ticket.bind(dict(decision, **change), packet)
    with pytest.raises(composition().InputError):
        ticket.bind(decision, dict(packet, request_id="stale"))
    tools = tools_double(session)
    tools.act(str(tools.observation_path), bound)
    assert session.task.take_action_cnt == 3 and not session.completion_events


def test_compact_ticket_round_trip_and_legacy_compatibility(tmp_path):
    session, packet, response = prepare(str(tmp_path))
    ticket = DecisionTicket(packet, composition().tool_specs("gpt_only"))
    decision = {key: response[key] for key in ("mode", "steps", "reason", "assessment")}
    if "press_arms" in ticket.branches["approve"]["required"]:
        decision["press_arms"] = []
    validate_shape({"decision": decision}, ticket.schema)
    bound = ticket.bind(decision, packet)
    assert bound["assessment"] == decision["assessment"]
    assert bound["proposal_id"] == packet["system0_proposal"]["proposal_id"]
    full = mixed_response(session, "approve", 3)["assessment"]
    legacy = dict(decision, assessment=full)
    validate_shape({"decision": legacy}, ticket.schema)
    assert ticket.bind(legacy, packet)["assessment"] == full
    changed = deepcopy(packet)
    changed["request_id"] = "stale"
    with pytest.raises(composition().InputError):
        ticket.bind(decision, changed)


def test_prefix_binds_only_stated_evidence_on_the_current_stage(tmp_path):
    session, packet, response = prepare(str(tmp_path))
    ticket = DecisionTicket(packet, composition().tool_specs("gpt_only"))
    facts = dict(response["assessment"])
    facts.pop("current_subgoal")
    short = dict(mode="approve", steps=3, assessment=facts)
    if "press_arms" in ticket.branches["approve"]["required"]:
        short["press_arms"] = []
    validate_shape({"decision": short}, ticket.schema)
    expected = dict(
        short,
        reason=facts["intent_evidence"],
        assessment=dict(facts, current_subgoal=packet["system05"]["current_subtask"]),
    )
    assert ticket.bind(short, packet) == ticket.bind(expected, packet)
    for invalid in (
        dict(short, mode="eef"),
        dict(short, interaction_outcome={}),
        dict(short, after_press_successor={}),
        dict(short, assessment={}),
        dict(short, assessment=dict(facts, intent_evidence="")),
    ):
        with pytest.raises((ValueError, composition().InputError)):
            ticket.bind(invalid, packet)
    with pytest.raises(composition().InputError):
        ticket.bind(short, dict(packet, request_id="stale"))
    assert session.task.take_action_cnt == 0


@pytest.mark.parametrize(
    "fault", ["misaligned", "too_many", "eef", "combined", "missing_evidence"]
)
def test_compact_cannot_weaken_permissions(tmp_path, fault):
    session, packet, response = prepare(str(tmp_path))
    tools = tools_double(session)
    if fault == "misaligned":
        response["assessment"]["intent_status"] = "misaligned"
    elif fault == "too_many":
        response["steps"] = 33
    elif fault == "eef":
        response["mode"] = "eef"
    elif fault == "combined":
        response["interaction_outcome"] = {"acquired_arms": ["right"]}
    else:
        response["assessment"]["execution_evidence"] = ""
    with pytest.raises((ValueError, composition().InputError)):
        tools.act(str(tools.observation_path), response)
    assert session.task.take_action_cnt == 0


def test_uncertain_or_failed_outcome_is_not_rewritten_as_success():
    for status in ("uncertain", "failed"):
        assessment = dict(
            current_subgoal="Continue the goal",
            execution_status=status,
            execution_evidence="The prior effect is not confirmed."
            if status == "uncertain"
            else "The previous grasp was empty.",
            intent_status="aligned",
            intent_evidence="The exact candidate approaches the suitable grasp pose.",
        )
        saved = deepcopy(assessment)
        assert (
            validate_assessment(
                dict(mode="approve", assessment=assessment), {"step_id": 5}
            )
            == "none"
        )
        assert assessment == saved


def test_exported_robot_reference_can_validate_without_framework_imports(tmp_path):
    import subprocess, sys
    from pathlib import Path
    import event_trigger.policy_agent.robodojo.robodojo_server.gate_assessment as gate

    target = tmp_path / "gate_assessment.py"
    target.write_text(Path(gate.__file__).read_text())
    program = """import importlib.util,sys
spec=importlib.util.spec_from_file_location('isolated_gate',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
assessment=dict(current_subgoal='Approach',execution_status='uncertain',execution_evidence='Effect remains occluded.',intent_status='aligned',intent_evidence='The candidate continues a clear approach.')
assert module.validate_assessment(dict(mode='approve',assessment=assessment),dict(step_id=2))=='none'
assert 'event_trigger' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", program, str(target)], check=True)
