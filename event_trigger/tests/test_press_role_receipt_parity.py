"""Real routing regressions for provisional motion and reusable press receipts."""

from copy import deepcopy

import pytest
import test_press_lowpoint as low_fixture
import test_press_routine as routine_fixture
from support import composed_tools_double, composition, evidence, mixed_response
from event_trigger.engine import press_lowpoint as low
from event_trigger.engine import press_routine as routine
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


@pytest.fixture
def confirmed():
    h = low_fixture.PressLowPointTests()
    h.setUp()
    try:
        r = h.response("visual_confirmed")
        r["assessment"]["execution_status"] = "progressing"
        h.execute(r)
        # Exercise physical handback, not the separate sparse continuation.
        h.s._press_profile["routine_manual"] = True
        yield h.s
    finally:
        h.doCleanups()


@pytest.mark.parametrize("coverage", ["matched", "partial", "absent", "unretreated"])
def test_schema_and_host_agree_on_effect_receipt(confirmed, coverage):
    s = confirmed
    if coverage == "partial":
        # The recorded defect: an independent acquisition also retained an
        # unresolved press-motion record, while the receipt covered only left.
        s._mixed_grasp["goals"]["right"] = "acquire"
        s._mixed_grasp["arms"].append("right")
        s._mixed_grasp["press_motion"]["right"] = dict(
            anchor_z=0.1, descended=True, retreated=True
        )
    elif coverage == "absent":
        s._press_profile.pop("low_confirmation")
    elif coverage == "unretreated":
        s._press_profile["low_confirmation"]["low_z"]["left"] = 1.0
    s.publish("Check exact receipt coverage before handback")
    tools = composed_tools_double(s)
    ticket = DecisionTicket(tools.request, composition().tool_specs(hybrid_direct=True))
    branch = ticket.branches["keep_system0"]
    needs_effect = coverage != "matched"
    assert ("press_actuation_steps" in branch["properties"]) == needs_effect
    r = mixed_response(s, "keep_system0", 1)
    r["evidence"] = evidence(s)
    if needs_effect:
        with pytest.raises(ValueError, match="observed effect ACKs"):
            s._validate_interaction_handback(r)
        r["press_actuation_steps"] = {"left": 3}
    before = (s.task.take_action_cnt, deepcopy(s._condition_summary()), len(s.reviews))
    decision = {k: v for k, v in r.items() if k in branch["properties"]}
    bound = ticket.bind(decision, tools.request)
    assert s._validate_interaction_handback(bound) is not None
    assert (s.task.take_action_cnt, s._condition_summary(), len(s.reviews)) == before


@pytest.mark.parametrize("identity_field", ["owner_epoch", "instance_id", "goal"])
def test_effect_cannot_cross_owner_or_occurrence(confirmed, identity_field):
    s = confirmed
    receipt = s._press_profile["low_confirmation"]
    receipt["identity"][identity_field] = "previous"
    assert low.confirmed(s) is None
    s.publish("Stale receipt must not be offered as confirmed")
    ticket = DecisionTicket(
        composed_tools_double(s).request, composition().tool_specs(hybrid_direct=True)
    )
    assert "press_actuation_steps" in ticket.branches["keep_system0"]["properties"]


@pytest.fixture
def unexpected_arm():
    h = routine_fixture.PressRoutineTests()
    h.setUp()
    try:
        s = h.s
        s.model.fixed_heights = lambda i, ack, q: (
            0.1,
            [0.09, 0.08, 0.07, 0.075][min(i, 3)]
            if ack == 0
            else float(q[9]) + 0.004 * (i + 1),
        )
        s._discard_system0_suffix()
        s._prepare_fresh_system0_proposal()
        s.publish("Actual right-arm candidate with provisional left intent")
        h.run_policy()
        assert s.task.take_action_cnt == 3
        assert s.current_event["type"] == "PRESS_LOW_POINT_REVIEW"
        assert [i["arm"] for i in low.candidates(s)] == ["right"]
        assert s._press_arms() == {"left"}
        assert "right" not in s._press_cycles()
        assert "right" not in s._mixed_grasp["goals"]
        del s.publish
        s._next_event = deepcopy(s.current_event)
        s.publish("Review provisional actual stroke once")
        yield s
    finally:
        h.doCleanups()


def test_preparation_does_not_create_a_second_press_obligation(unexpected_arm):
    s = unexpected_arm
    r = mixed_response(s, "approve", 1)
    r.update(press_low_decision="preparation", press_actions=None)
    before = len(s.reviews)
    with s.bind_operation_review(r):
        s.run_approved_policy(r)
    # A preparation judgment resumes aligned sparse policy to the existing
    # semantic event; it does not manufacture another interaction review.
    assert s.task.take_action_cnt == 8
    assert len(s.reviews) == before + 1
    assert s._press_arms() == {"left"}
    assert "right" not in s._mixed_grasp["goals"]
    assert "right" not in s._mixed_grasp.get("press_motion", {})
    assert not low.candidates(s)


def test_explicit_other_arm_effect_supports_withdrawal_in_the_same_decision(
    unexpected_arm,
):
    s = unexpected_arm
    r = mixed_response(s, "approve", 1)
    r.update(press_low_decision="visual_confirmed", press_actions={"right": "unload"})
    before = len(s.reviews)
    with s.bind_operation_review(r):
        s.run_approved_policy(r)
    assert s.task.take_action_cnt == 4
    assert len(s.reviews) == before + 1
    assert low.confirmed(s)["arms"] == ["right"]
    assert low.confirmed(s)["retreated"]
    assert s._press_cycles()["right"]["start"] == 0
    assert s._press_cycles()["right"]["low"] == 3


def test_other_arm_confirmation_cannot_hide_a_new_stroke_and_rolls_back(unexpected_arm):
    s = unexpected_arm
    s.model.pending_actions[0][9] = 0.075
    s.model.pending_actions[1][9] = 0.06
    s.publish("A retreat then a separate descent is not one confirmed prefix")
    assert s.packet["press_review"]["low_point"]["visual_prefix_steps_max"] == 1
    before = deepcopy((s._press_profile, s._mixed_grasp))
    r = mixed_response(s, "approve", 2)
    r.update(press_low_decision="visual_confirmed", press_actions={"right": "load"})
    with pytest.raises(ValueError, match="renewed descent"):
        with s.bind_operation_review(r):
            s.run_approved_policy(r)
    assert (s._press_profile, s._mixed_grasp) == before
    assert s.task.take_action_cnt == 3
    assert low.confirmed(s) is None


def test_passive_candidate_keeps_declared_and_existing_mixed_obligations(
    unexpected_arm,
):
    s = unexpected_arm
    for role in ("acquire", "release"):
        s._mixed_grasp["goals"]["right"] = role
        before = deepcopy(s._mixed_grasp)
        routine.reconcile_arms(s, [dict(arm="right")])
        assert s._mixed_grasp == before
        assert s._press_arms() == {"left"}
