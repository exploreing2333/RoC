from copy import deepcopy
from types import SimpleNamespace
import pytest

from event_trigger.engine.event_supervisor import ThreeEventDirectSession
from event_trigger.engine.progress_reference import acknowledge
from test_progress_stride_events import monitor, observe, feed


def reviewed(ack=41):
    s = monitor(2)
    s.owner = "system0"
    s.owner_epoch = 0
    s.task = SimpleNamespace(take_action_cnt=ack)
    s.current_event = dict(type="SUBTASK_SUBMISSION_REVIEW")
    s._pending_transition = lambda: dict(proposal_id="next")
    s._mixed_response = dict(
        mode="keep_system0",
        request_id="review",
        assessment=dict(execution_status="progressing", intent_status="aligned"),
    )
    return s


@pytest.mark.parametrize(
    "cut,values",
    [
        (
            5,
            [
                0.086905,
                0.579289,
                0.994032,
                0.995806,
                0.025887,
                0.04979,
                0.020364,
                0.029098,
                0.034565,
                0.031204,
            ],
        ),
        (
            5,
            [
                0.028533,
                0.623601,
                0.827849,
                0.976798,
                0.033741,
                0.059332,
                0.244263,
                0.018328,
                0.082916,
                0.02252,
            ],
        ),
        (
            1,
            [
                0.750726,
                0.652882,
                0.062022,
                0.996804,
                0.020957,
                0.021778,
                0.03549,
                0.032895,
                0.081388,
                0.079969,
            ],
        ),
        (
            5,
            [
                0.457066,
                0.647288,
                0.985224,
                0.956198,
                0.061426,
                0.112203,
                0.054953,
                0.146533,
                0.080064,
                0.057183,
            ],
        ),
        (
            6,
            [
                0.473974,
                0.6765,
                0.983243,
                0.99067,
                0.093312,
                0.09036,
                0.188986,
                0.150129,
                0.070242,
                0.074705,
            ],
        ),
        (
            7,
            [
                0.172296,
                0.335898,
                0.741057,
                0.906778,
                0.080418,
                0.964713,
                0.094679,
                0.025625,
                0.073614,
                0.042284,
                0.028787,
            ],
        ),
    ],
)
def test_recorded_early_completion_declines_do_not_repeat_the_review(cut, values):
    # Recorded Monitor numbers only; this is not a robot-success assertion.
    s = reviewed(cut)
    alarms = []
    for i, v in enumerate(values):
        source = 2 * i
        if source > cut and not getattr(s, "_decline_reference", None):
            assert acknowledge(s)
        event = observe(s, source, v)
        if event:
            alarms.append(event["type"])
    assert "PROGRESS_DECLINE_REVIEW" not in alarms
    assert len(s.model._episode_progress_records) == len(values)
    assert s._trend_start == 0


def test_new_decline_rearms_without_resetting_stage_age_or_stagnation():
    s = reviewed(41)
    feed(s, range(0, 42, 2), 0.8)
    assert acknowledge(s)
    feed(s, range(42, 80, 2), 0.7)
    alarms = feed(s, range(80, 108, 2), 0.3)
    assert any(e["type"] == "PROGRESS_DECLINE_REVIEW" for e in alarms)
    assert s._trend_start == 0
    s = reviewed(81)
    feed(s, range(0, 82, 2), 0.22)
    assert acknowledge(s)
    alarms = feed(s, range(82, 106, 2), 0.22)
    assert alarms[-1]["type"] == "PROGRESS_STAGNATION_REVIEW"
    assert alarms[-1]["evidence"]["stage_age"] == 104


@pytest.mark.parametrize(
    "change",
    [
        "uncertain",
        "failed",
        "misaligned",
        "progress_event",
        "additional",
        "prefix",
        "owner",
    ],
)
def test_no_rebase_of_unresolved_or_unrelated_alarm(change):
    s = reviewed()
    if change in ("uncertain", "failed"):
        s._mixed_response["assessment"]["execution_status"] = change
    elif change == "misaligned":
        s._mixed_response["assessment"]["intent_status"] = change
    elif change == "progress_event":
        s.current_event["type"] = "PROGRESS_DECLINE_REVIEW"
    elif change == "additional":
        s.current_event["additional_events"] = [dict(type="PROGRESS_DECLINE_REVIEW")]
    elif change == "prefix":
        s._mixed_response["steps"] = 3
    elif change == "owner":
        s.owner = "gpt"
    assert acknowledge(s) is None


def test_same_proposal_cannot_repeatedly_erase_new_progress_and_same_label_instance_resets():
    s = reviewed()
    feed(s, range(0, 42, 2), 0.8)
    assert acknowledge(s)
    feed(s, range(42, 60, 2), 0.7)
    before = deepcopy(s._decline_reference)
    s.task.take_action_cnt = 59
    assert acknowledge(s) is None
    assert s._decline_reference == before
    s.semantic_version = 1
    observe(s, 60, 0.7)
    feed(s, range(62, 80, 2), 0.7)
    assert s._decline_reference is None
    assert s._trend_start == 60
