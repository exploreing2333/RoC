"""Independent physical interactions can share one stage and one event review."""

from copy import deepcopy
import pytest

from support import session_double
from event_trigger.engine import press_routine
from event_trigger.interaction_intent import press_outcome_arms


@pytest.fixture
def mixed(tmp_path):
    s = session_double(tmp_path)
    s.task_name = "operate_latch_and_pick"
    s.task.ownrobot.state[[2, 9]] = 0.1
    s.task.ownrobot.state[[6, 13]] = 1.0
    s.native.last_obs = s.native.observation()
    s._prepare_fresh_system0_proposal()
    for action in s.model.pending_actions:
        action[[2, 9]] = 0.1
        action[[6, 13]] = 1.0
    s._press_profile = dict(
        goal=s._operation_goal(),
        arms=("left",),
        entry_step_id=0,
        outcome_verified=False,
    )
    return s


def test_other_arm_acquisition_and_press_share_one_pre_execution_window(mixed):
    s = mixed
    for action in s.model.pending_actions:
        action[2] = 0.08
        action[13] = 0.1
    original = [a.tolist() for a in s.model.pending_actions]
    event = s._operation_event()
    assert event["evidence"]["presses"] and event["evidence"]["closures"]
    assert s._mixed_grasp["goals"] == {"left": "press", "right": "acquire"}
    s._operation_event()
    assert s._mixed_grasp["goals"] == {"left": "press", "right": "acquire"}
    assert len([e for e in s.mixed_grasp_events if e["event"] == "enter"]) == 1
    assert not s.task.actuator_calls
    assert [a.tolist() for a in s.model.pending_actions] == original


def test_sparse_press_continuation_does_not_hide_other_arm_acquisition(mixed):
    s = mixed
    s.task_name = "episode_alpha"
    s.press_routine_config = dict(enabled=True)
    s.model.pending_actions[0][13] = 0.1
    assert press_routine.available(s)
    assert not press_routine.suppress_nominal_review(s)
    assert s._operation_event() is not None
    assert s._mixed_grasp["goals"]["right"] == "acquire"
    assert not s.task.actuator_calls


def test_explicit_bilateral_preparation_preserves_sparse_press_behavior(mixed):
    s = mixed
    s._press_profile["preparation_arms"] = ("left", "right")
    for action in s.model.pending_actions:
        action[[6, 13]] = 0.1
    assert s._operation_event() is None
    assert s._mixed_grasp is None
    assert not s.task.actuator_calls


def test_same_arm_grasp_and_press_obligations_are_not_merged(mixed):
    s = mixed
    s._press_profile["preparation_arms"] = ()
    for action in s.model.pending_actions:
        action[2] = 0.08
        action[6] = 0.1
    assert s._operation_event() is not None
    assert s._mixed_grasp["goals"]["left"] == "acquire"
    assert press_outcome_arms(s._mixed_grasp) == {"left"}
    assert not s._acquired_grasp_arms


def test_stage_with_later_same_arm_grasp_keeps_its_acquisition_cues(mixed):
    s = mixed
    s._press_profile.update(preparation_arms=(), outcome_verified=True)
    s.task.ownrobot.state[6] = 0.0
    s.native.last_obs = s.native.observation()
    s.model.pending_actions[0][6] = 1.0
    s.model.pending_actions[1][6] = 0.1
    assert s._operation_event() is not None
    assert s._mixed_grasp["goals"]["left"] == "acquire"


def test_opening_during_press_preparation_creates_no_release_obligation(mixed):
    s = mixed
    s._press_profile["preparation_arms"] = ("left", "right")
    s._acquired_grasp_arms.add("right")
    s.task.ownrobot.state[13] = 0.1
    s.native.last_obs = s.native.observation()
    assert s._operation_event() is None
    assert s._mixed_grasp_scope() is None


def test_invalid_preparation_is_rejected_without_state_or_motion(mixed):
    s = mixed
    s.publish("Existing operation review")
    s.packet["operation_review"] = dict(target="current_subtask", press_arms=["left"])
    saved = deepcopy(s._press_profile)
    with pytest.raises(ValueError, match="distinct arms"):
        with s.bind_operation_review(
            dict(
                mode="keep_system0",
                request_id=s.request_id,
                press_arms=["left"],
                press_preparation_arms=["right", "right"],
            )
        ):
            pytest.fail("Invalid declaration reached execution")
    assert s._press_profile == saved
    assert not s.task.actuator_calls


def test_default_review_follows_press_intent_not_task_name(mixed):
    s = mixed
    s.press_routine_config = None
    assert press_routine.enabled(s)
    s._press_profile["arms"] = ()
    assert not press_routine.enabled(s)
    s.task_name = "episode_alpha"
    assert not press_routine.enabled(s)


def test_generic_press_low_and_other_arm_closing_are_one_review():
    from test_press_routine import PressRoutineTests
    from event_trigger.engine import press_lowpoint

    fixture = PressRoutineTests()
    fixture.setUp()
    try:
        s = fixture.s
        s.task_name = "operate_latch_and_pick"
        s.press_routine_config = None
        fixture.run_policy()
        assert s.task.take_action_cnt == 3
        assert s.current_event["type"] == "PRESS_LOW_POINT_REVIEW"
        s._press_profile["preparation_arms"] = ("left",)
        s.model.pending_actions[0][13] = 0.1
        before = len(s.reviews)
        event = s._operation_event()
        assert event["type"] == "PRESS_LOW_POINT_REVIEW"
        assert event["evidence"]["closures"] or event["evidence"]["trends"]
        assert s._mixed_grasp["goals"] == {"left": "press", "right": "acquire"}
        assert press_lowpoint.candidates(s)
        assert not press_routine.available(s)
        assert len(s.reviews) == before and s.task.take_action_cnt == 3
        del s.publish
        s._next_event = event
        packet = s.publish("Combined loaded press and independent acquisition")
        assert "low_point" in packet["press_review"]
        assert packet["mixed_control"]["goals"]["right"] == "acquire"
        assert "after_motion_successor_id" not in packet["press_review"]["low_point"]
        from support import evidence, mixed_response

        for action in s.model.pending_actions:
            action[13] = 0.1
        s.publish("Exact candidate retains its independent acquisition")
        response = mixed_response(s, "approve", 2)
        response.update(
            press_low_decision="visual_confirmed", press_actions={"left": "unload"}
        )
        with s.bind_operation_review(response):
            s.run_approved_policy(response)
        assert press_lowpoint.confirmed(s)["retreated"]
        assert s._mixed_grasp_scope()["goals"]["right"] == "acquire"
        handback = mixed_response(s, "keep_system0", 1)
        handback["evidence"] = evidence(s)
        handback.pop("acquired_arms", None)
        with pytest.raises(ValueError, match="visually acquired"):
            s._validate_interaction_handback(handback)
    finally:
        fixture.doCleanups()


def test_loaded_low_preserves_earlier_same_arm_acquisition():
    from test_press_routine import PressRoutineTests
    from event_trigger.engine import press_lowpoint

    fixture = PressRoutineTests()
    fixture.setUp()
    try:
        s = fixture.s
        fixture.run_policy()
        # The earlier close is no longer in the candidate. Its unresolved
        # acquisition must survive this press review and its later receipt.
        s._mixed_grasp["goals"]["left"] = "acquire"
        assert not any(s._acquisition_cues().values())
        assert press_lowpoint.event(s)["type"] == "PRESS_LOW_POINT_REVIEW"
        assert s._mixed_grasp["goals"]["left"] == "acquire"
        assert press_outcome_arms(s._mixed_grasp) == {"left"}
    finally:
        fixture.doCleanups()


def test_held_object_transport_is_not_reclassified_as_a_press_low():
    from test_press_routine import PressRoutineTests
    from event_trigger.engine import press_lowpoint

    fixture = PressRoutineTests()
    fixture.setUp()
    try:
        s = fixture.s
        s.task_name = "pick_and_press"
        fixture.run_policy()
        s._acquired_grasp_arms.add("left")
        s.task.ownrobot.state[6] = 0.1
        s.native.last_obs = s.native.observation()
        for action in s.model.pending_actions:
            action[6] = 0.1
        assert not press_lowpoint.candidates(s)
        assert s._acquired_grasp_arms == {"left"}
    finally:
        fixture.doCleanups()
