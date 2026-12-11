from copy import deepcopy

import pytest

from event_trigger.policy_agent.robodojo.skill.instruction_delivery import (
    InstructionDelivery,
    current_frame_review,
)
from event_trigger.policy_agent.robodojo.skill.interaction_images import InteractionImages
from event_trigger.paths import SKILL_ROOT
from test_interaction_images import InteractionImageTests as _ImageFixture


@pytest.mark.parametrize(
    ("skill", "fields", "term"),
    [
        ("robot-grasp-mix", {}, "grip"),
        (
            "robot-grasp-mix",
            dict(press_review=dict(low_point=dict(at_ack=4))),
            "loading guide",
        ),
        (
            "robot-subtask-handoff",
            dict(pending_transition=dict(proposal_id="p")),
            "handoff",
        ),
        ("robot-event-review", {}, "actionable"),
    ],
)
def test_current_review_uses_real_cameras_without_marking_old_images_seen(
    skill, fields, term
):
    fixture = _ImageFixture()
    fixture.setUp()
    try:
        packet = dict(
            fixture.packet, skill_route=dict(skill=skill), owner="system0", **fields
        )
        delivery = InstructionDelivery()
        images = InteractionImages()
        view = delivery.prepare(packet, SKILL_ROOT)
        assert term in view["current_frame_review"]
        assert "Skip historical lookup" in view["current_frame_review"]
        assert not images.prepare(
            packet,
            fixture.rows,
            current_attached=True,
            include_landmarks=not bool(view["current_frame_review"]),
        )
        images.commit()
        assert images.sent == {images.identity(i) for i in packet.get("images", [])}
        delivery.commit()
        assert (
            delivery.prepare(packet, SKILL_ROOT)["current_frame_review"]
            == view["current_frame_review"]
        )
        terminal = deepcopy(packet)
        terminal["task_completion_review"] = dict(status="awaiting_review")
        terminal_view = delivery.prepare(terminal, SKILL_ROOT)
        assert "Only if a missing fact" in terminal_view["current_frame_review"]
        assert "Skip historical lookup" not in terminal_view["current_frame_review"]
        assert not images.prepare(
            terminal,
            fixture.rows,
            current_attached=True,
            include_landmarks=not bool(terminal_view["current_frame_review"]),
        )
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize(
    ("owner", "skill", "event", "modes", "cue"),
    [
        (
            "system0",
            "robot-grasp-mix",
            "PROGRESS_DECLINE_REVIEW",
            ["keep_system0", "accept_transition"],
            "immediate motion",
        ),
        (
            "system0",
            "robot-grasp-mix",
            "INTERACTION_MIX_REVIEW",
            ["approve", "accept_transition"],
            "unfinished work",
        ),
        ("system0", "robot-grasp-mix", "INTERACTION_MIX_REVIEW", ["approve"], "grip"),
        (
            "system0",
            "robot-event-review",
            "SUBTASK_SUBMISSION_REVIEW",
            ["accept_transition"],
            "handoff",
        ),
        (
            "system0",
            "robot-event-review",
            "SUBTASK_SUBMISSION_REVIEW",
            ["eef", "verify_completion"],
            "reference and current views",
        ),
        (
            "gpt",
            "robot-direct-control",
            None,
            ["eef", "verify_completion"],
            "recovery move",
        ),
    ],
)
def test_pending_successor_keeps_active_request_and_candidates(
    owner, skill, event, modes, cue
):
    packet = dict(
        owner=owner,
        skill_route={"skill": skill},
        supervisor_event={"type": event},
        pending_transition={"proposal_id": "future"},
        allowed_decisions=modes,
    )
    before = deepcopy(packet)
    result = InstructionDelivery().prepare(packet, SKILL_ROOT)
    assert cue in result["current_frame_review"]
    if cue == "handoff":
        assert "Skip historical lookup" in result["current_frame_review"]
    assert result["allowed_decisions"] == before["allowed_decisions"]
    assert result["pending_transition"] == before["pending_transition"]
    assert packet == before
    terminal = dict(packet, task_completion_review={"status": "pending"})
    assert "whole-task completion" in current_frame_review(terminal)
