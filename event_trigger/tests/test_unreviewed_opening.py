"""Native policy continues through an opening to the next independent event."""

import json

import pytest
from support import session_double, composition
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.skill.compact_assessment import (
    PREFIX_FIELDS,
    expand_prefix,
    offered,
)
from event_trigger.policy_agent.robodojo.robodojo_server.gate_assessment import (
    validate_assessment,
)
from test_press_lowpoint_recorded import DATA, session as loaded_session


def opening_session(root):
    s = session_double(root, legacy_release_review=False)
    assert not s.review_gripper_release
    s.task.take_action_cnt = s.model.step_count = 1
    s.task.ownrobot.state[[6, 13]] = [0.08, 1.0]
    s.native.last_obs = s.native.observation()
    s._prepare_fresh_system0_proposal()
    s._acquired_grasp_arms.add("left")
    s.task.step_lim = 150
    s._submission_event = lambda: None
    s._progress_event = lambda: None
    for i, action in enumerate(s.model.pending_actions):
        action[[6, 13]] = [0.08 if i < 8 else 0.8, 1.0]
    return s


def test_opening_executes_exact_commands_through_replans_until_fresh_acquisition(
    tmp_path,
):
    s = opening_session(tmp_path)
    expected = [a.copy() for a in s.model.pending_actions]
    s.model.fixed_openings = lambda i, ack: [0.3 if ack >= 65 else 0.8, 1.0]
    assert s._operation_event() is None
    assert s._mixed_grasp_scope() is None
    assert s._acquired_grasp_arms == {"left"}
    s.publish("ordinary delegation")
    s.current_event = None
    reply = s.run_until_event(request_id=s.request_id, reason="Continue current policy")
    assert s.task.take_action_cnt == 65
    for got, want in zip(s.task.actuator_calls, expected):
        assert got.tolist() == want.tolist()
    assert s._mixed_grasp_scope()["goals"] == {"left": "acquire"}
    assert "left" not in s._acquired_grasp_arms
    assert s._released_grasp_arms["left"] == s._operation_goal()
    assert not any("release" in row["event"] for row in s.mixed_grasp_events)
    assert reply["packet"]["supervisor_event"]["type"] == "INTERACTION_MIX_REVIEW"


def test_opening_and_other_hand_grasp_only_request_the_grasp(tmp_path):
    s = opening_session(tmp_path)
    for action in s.model.pending_actions:
        action[13] = 0.3
    s._next_event = s._operation_event()
    assert s._next_event["evidence"]["releases"] == []
    assert s._mixed_grasp_scope()["goals"] == {"right": "acquire"}
    packet = s.publish("right acquisition")
    ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
    assert '"release_outcomes"' not in json.dumps(ticket.schema)


def test_compact_deepen_requires_current_validated_low_and_no_completion(tmp_path):
    s = loaded_session(219)
    ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
    previous = DATA["cases"]["219"]["decision"]
    response = {
        k: v for k, v in previous.items() if k in ticket._branch("eef")["properties"]
    }
    response["press_low_decision"] = "deepen"
    response["assessment"] = {k: previous["assessment"][k] for k in PREFIX_FIELDS}
    response.pop("reason", None)
    assert offered(s.packet, "eef", response)
    expanded = expand_prefix(s.packet, response)
    assert (
        expanded["assessment"]["current_subgoal"]
        == s.packet["system05"]["current_subtask"]
    )
    req = dict(step_id=219, reviewed_press_loading=True)
    assert validate_assessment(expanded, req) == "reviewed_press_loading"
    successor = dict(proposal_id="next", other_requirements_satisfied=True)
    combined = dict(expanded, after_press_successor=successor)
    assert (
        validate_assessment(combined, dict(req, offered_press_successor_id="next"))
        == "reviewed_press_loading"
    )
    with pytest.raises(ValueError):
        validate_assessment(combined, dict(req, offered_press_successor_id="stale"))
    with pytest.raises(ValueError):
        validate_assessment(combined, req)

    with pytest.raises(ValueError):
        validate_assessment(expanded, dict(req, reviewed_press_loading=False))
    for change in (
        {"press_low_decision": "visual_confirmed"},
        {"after_press_successor": {}},
        {"interaction_outcome": {}},
        {"press_low_decision": "preparation"},
    ):
        assert not offered(s.packet, "eef", dict(response, **change))
        with pytest.raises(ValueError):
            validate_assessment(dict(expanded, **change), req)


def test_fault_during_policy_execution_still_interrupts_independently(tmp_path):
    s = opening_session(tmp_path)
    s._experience.append(
        dict(
            source="SYSTEM0_POLICY",
            after_step_id=1,
            controller_status=dict(executed=True, tracking_ok=False),
        )
    )
    event = s._operation_event()
    assert event["type"] == "SYSTEM0_EXECUTION_EXCEPTION"
    assert s._mixed_grasp_scope() is None
    s._experience[-1]["controller_status"]["tracking_ok"] = True
    assert s._operation_event() is None
