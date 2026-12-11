from copy import deepcopy
from types import SimpleNamespace
import json
import pytest

from event_trigger.policy_agent.robodojo.skill.evidence_tool import (
    collect,
    respond,
    commit_delivery,
)
from event_trigger.policy_agent.robodojo.skill.interaction_images import InteractionImages
from event_trigger.launcher.receipt_presentation import compact, expand
from test_interaction_images import InteractionImageTests


@pytest.fixture
def evidence():
    fixture = InteractionImageTests()
    fixture.setUp()
    fixture.packet["system05"] = dict(current_subtask="Press the left button one time.")
    yield fixture
    fixture.doCleanups()


def test_one_tool_result_delivers_ordered_motion_and_rgb_without_execution(
    evidence, tmp_path
):
    rows = evidence.rows
    before = deepcopy(rows)
    result, paths = collect(
        dict(
            selections=[
                dict(acks=[[2, 5]], arm="left", fields=["after_step_id", "after_eef"]),
                dict(steps=[2, 3, 4, 5], camera="cam_high", crop=[0, 0, 4, 4], scale=2),
            ]
        ),
        rows,
        step=6,
        directory=tmp_path,
    )
    envelope = json.loads(result["contentItems"][0]["text"])
    data = envelope["records"]
    assert [r["after_step_id"] for r in data[0]] == [2, 3, 4, 5]
    assert data[1]["actual_frames"] == [dict(ack=i) for i in [2, 3, 4, 5]]
    assert len(result["contentItems"]) == 1
    assert envelope["image_paths"] == [str(p) for p in paths]
    assert "base64" not in json.dumps(result)
    assert len(paths) == 1 and rows == before


@pytest.mark.parametrize(
    "selection",
    [
        dict(steps=[7]),
        dict(steps=[2], fields=["eef"]),
        dict(steps=[2], camera="cam_high", scale=5),
        dict(acks=[[4, 2]]),
    ],
)
def test_invalid_fields_bounds_and_future_images_are_rejected(
    evidence, tmp_path, selection
):
    with pytest.raises(ValueError):
        collect(dict(selections=[selection]), evidence.rows, step=6, directory=tmp_path)


def test_failed_transport_cannot_learn_a_crop_or_mark_images_delivered(
    evidence, tmp_path
):
    class Transport:
        def reply(self, *args):
            raise ConnectionError("missing delivery receipt")

    delivery = InteractionImages(tmp_path / "context/image_receipts.json")
    delivery.prepare(evidence.packet, evidence.rows, current_attached=True)
    policy = SimpleNamespace(
        agent_workspace=tmp_path, transport=Transport(), _interaction_images=delivery
    )
    rollout = SimpleNamespace(
        tick=6, session=SimpleNamespace(_experience=evidence.rows)
    )
    event = dict(
        id=1,
        params=dict(
            arguments=dict(
                selections=[dict(steps=[2], camera="cam_high", crop=[0, 0, 4, 4])]
            )
        ),
    )
    with pytest.raises(ConnectionError):
        respond(policy, rollout, event)
    assert not delivery.regions and not delivery.sent


@pytest.mark.parametrize("changed", [False, True])
def test_nested_tool_completion_never_claims_image_visibility(
    evidence, tmp_path, changed
):
    class Transport:
        def reply(self, identifier, result):
            self.result = result

    delivery = InteractionImages(tmp_path / "context/image_receipts.json")
    delivery.prepare(evidence.packet, evidence.rows, current_attached=True)
    policy = SimpleNamespace(
        agent_workspace=tmp_path, transport=Transport(), _interaction_images=delivery
    )
    rollout = SimpleNamespace(
        tick=6, session=SimpleNamespace(_experience=evidence.rows)
    )
    event = dict(
        id=1,
        params=dict(
            callId="read-one",
            arguments=dict(
                selections=[dict(steps=[2], camera="cam_high", crop=[0, 0, 4, 4])]
            ),
        ),
    )
    respond(policy, rollout, event)
    assert delivery.regions  # Explicit crop selection, not pixel delivery.
    before = set(delivery.sent)
    item = dict(
        id="read-one",
        tool="read_evidence",
        status="completed",
        **policy.transport.result,
    )
    if changed:
        item["contentItems"][0]["text"] = "changed"
    assert commit_delivery(policy, item) is False
    assert delivery.sent == before


def test_delivered_crop_reuses_same_target_all_turn_frames_but_not_other_goal(
    evidence, tmp_path
):
    delivery = InteractionImages(tmp_path / "context/image_receipts.json")
    delivery.prepare(evidence.packet, evidence.rows, current_attached=True)
    _, paths = collect(
        dict(
            selections=[dict(steps=[2], camera="cam_high", crop=[0, 0, 4, 4], scale=2)]
        ),
        evidence.rows,
        step=6,
        directory=tmp_path / "scratch",
    )
    delivery.record_view(paths[0])
    assert not delivery.sent  # Crop delivery must not claim full-frame delivery.
    frames = delivery.prepare(evidence.packet, evidence.rows, current_attached=True)
    assert frames[0]["role"] == "actor_selected_region_before_low_after"
    sidecar = json.loads(
        __import__("pathlib").Path(frames[0]["path"] + ".sources.json").read_text()
    )
    # Explicit earlier reference 2 + original landmarks 3/4/5 + actual endpoint 6.
    assert sidecar["source_images"] == [r["after_images"][0] for r in evidence.rows[1:]]
    evidence.packet["system05"]["current_subtask"] = "Press the middle button one time."
    frames = delivery.prepare(evidence.packet, evidence.rows, current_attached=True)
    assert frames[0]["role"] == "fixed_before"
    evidence.packet["episode_id"] = "another"
    assert (
        delivery.prepare(evidence.packet, evidence.rows, current_attached=True)[0][
            "role"
        ]
        == "fixed_before"
    )


def test_receipt_references_are_lossless_and_do_not_modify_candidate():
    pose = {
        "left": dict(position=[0.1, 0.2, 0.3], quaternion_wxyz=[1, 0, 0, 0]),
        "right": dict(position=[0.4, 0.5, 0.6], quaternion_wxyz=[1, 0, 0, 0]),
    }
    segment = dict(
        start_tick=1,
        end_tick=4,
        response=dict(reason="same approved operation " * 10),
        before_eef=pose,
        after_eef=pose,
    )
    original = dict(
        new_execution_segments=[segment, dict(segment, start_tick=4, end_tick=7)],
        previous_result=segment,
        system0_proposal=dict(commands=[[1, 2, 3]], proposal_id="current"),
    )
    result = compact(original)
    assert expand(result) == original
    assert len(json.dumps(result)) < len(json.dumps(original))
    assert result["system0_proposal"] == original["system0_proposal"]
