"""Applicability, exact current lookup and actual recipient history receipts."""

import base64
from copy import deepcopy
import json
from pathlib import Path

import pytest

from event_trigger.launcher import bounded_delivery as wire
from event_trigger.launcher import review_fields as fields
from test_evidence_api import pending, snapshot, write
from test_evidence_transport import transport


def test_committed_subtask_delivers_one_loading_guide_per_context():
    from event_trigger.paths import SKILL_ROOT
    from event_trigger.press_guidance import LOADING_GUIDE
    from event_trigger.policy_agent.robodojo.skill.instruction_delivery import InstructionDelivery

    delivery = InstructionDelivery()
    packet = dict(
        task="arbitrary_task",
        owner="system0",
        initial_goal_review=True,
        skill_route=dict(skill="robot-event-review"),
        system05=dict(current_subtask="Press the button."),
    )
    first = delivery.prepare(packet, SKILL_ROOT)
    body = (SKILL_ROOT / LOADING_GUIDE).read_text()
    assert first["input_guide"].count(body) == 1
    delivery.commit()
    assert "input_guide" not in delivery.prepare(packet, SKILL_ROOT)
    packet["system05"]["current_subtask"] = "Move the hand away."
    assert fields.press_history_preference(packet) is None


@pytest.mark.parametrize(
    "extra,recognized",
    [
        ({"task": "episode_alpha"}, False),
        (
            {
                "task": "unrelated",
                "system05": {"current_subtask": "Press the button with the left arm."},
            },
            True,
        ),
        (
            {
                "task": "unrelated",
                "system05": {"current_subtask": "Push the red button down."},
            },
            True,
        ),
        (
            {
                "task": "episode_alpha",
                "system05": {"current_subtask": "Return the hand to its initial pose."},
            },
            False,
        ),
        ({"system05": {"current_subtask": "Do not press the switch."}}, False),
        ({"system05": {"current_subtask": "Transport the espresso cup."}}, False),
        ({"pending_transition": {"candidate_subtask": "Press the switch."}}, False),
        (
            {"task": "another_task", "mixed_control": {"goals": {"right": "press"}}},
            True,
        ),
        ({"owner": "gpt", "press_review": {"states": {"left": "unloaded"}}}, True),
        ({"press_review": {"states": {}}}, True),
        ({"task": "arbitrary_episode_alias"}, False),
        (
            {"mixed_control": {"goals": {"left": "release"}}, "press_review": None},
            False,
        ),
    ],
)
def test_press_preference_is_public_advice_in_both_paths_without_native_changes(
    tmp_path, extra, recognized
):
    from test_compact_presentation import native_ticket, packet_at, acknowledge
    from event_trigger.launcher.presentation import present
    from event_trigger.launcher.contract_view import decode_contract, expanded

    data, ticket = native_ticket()
    data.update(extra)
    data["press_motion_constraints"] = fields.press_field(data, None)
    before = deepcopy(data)
    wrapper = packet_at(tmp_path, 0, data, ticket.schema)
    view = present(tmp_path, wrapper)
    preference = view.get("current_review", {}).get("evidence_preference")
    assert bool(preference) == recognized
    from event_trigger.policy_agent.robodojo.skill.instruction_delivery import (
        needs_loading_interface,
    )

    assert needs_loading_interface(data) == recognized
    if recognized and "system05" in extra:
        assert (
            view["current_review"]["evidence_preference_source"]
            == "system05_current_subtask"
        )
    assert data == before and view["input"] == before
    assert decode_contract(view["decision_contract"], view["types_added"]) == expanded(
        ticket.schema
    )
    projected = fields.project(view, data)
    assert projected["current_review"].get("evidence_preference") == preference
    assert not list(tmp_path.glob("**/decision.json"))
    # A new non-press snapshot does not inherit the previous task's preference.
    acknowledge(tmp_path, wrapper)
    next_data, _ = native_ticket()
    next_data.update(step_id=2, task="transport")
    next_data["press_motion_constraints"] = fields.press_field(next_data, None)
    next_view = present(tmp_path, packet_at(tmp_path, 1, next_data, ticket.schema))
    assert "evidence_preference" not in next_view.get("current_review", {})
    assert (
        "evidence_preference"
        not in fields.project(next_view, next_data)["current_review"]
    )


def test_loading_is_explicitly_not_applicable_and_candidate_header_is_adjacent():
    packet = dict(
        request_id="r",
        step_id=1500,
        owner="system0",
        press_review=dict(states=dict(left="loading")),
        system0_proposal=dict(
            candidate_motion_columns=["a", "b"], candidate_motion_units={"a": "um"}
        ),
    )
    packet["press_motion_constraints"] = fields.press_field(packet, None)
    view = dict(
        input=deepcopy(packet),
        standing_context=dict(
            candidate_motion_columns=["a", "b"], candidate_motion_units={"a": "um"}
        ),
        presentation_guide="Read standing_context.candidate_motion_columns.",
    )
    result = fields.project(view, packet)
    status = result["input"]["press_motion_constraints"]
    assert status["status"] == "not_applicable" and status["value"] is None
    assert not status["applicable"] and "loading" in status["reason"]
    assert fields.field(result, "press_motion_constraints") == status
    assert fields.field(result, "candidate_motion_columns")["value"] == ["a", "b"]
    assert not result["standing_context"]
    assert result["current_review"]["press_states"] == {"left": "loading"}
    assert (
        "input.system0_proposal.candidate_motion_columns"
        in result["presentation_guide"]
    )


def test_unloaded_missing_motion_is_missing_instead_of_not_applicable():
    packet = dict(press_review=dict(states=dict(left="unloaded")), system0_proposal={})
    status = fields.press_field(packet, None)
    assert (
        status["status"] == "missing"
        and status["applicable"]
        and status["value"] is None
    )
    constraints = dict(
        proposal_id="candidate",
        arms=dict(left=dict(maximum_unedited_inspection_prefix=0)),
    )
    assert fields.press_field(packet, constraints)["value"] == constraints


def test_direct_owner_without_policy_candidate_has_no_policy_prefix_bound():
    packet = dict(owner="gpt", press_review=dict(states=dict(left="unloaded")))
    status = fields.press_field(packet, None)
    assert status["status"] == "not_applicable" and not status["applicable"]
    packet["validation_correction"] = {"error": "Rejected"}
    assert fields.field(dict(input=packet), "validation_context")["status"] == "missing"


def test_exact_fields_query_preserves_scene_and_reports_required_missing(pending):
    view = json.loads((pending.folder / "view.json").read_text())
    view["input"]["press_motion_constraints"] = fields.press_field(
        dict(press_review=dict(states=dict(left="loading"))), None
    )
    view["input"]["system0_proposal"] = dict(
        proposal_id="candidate", candidate_motion_columns=["exact"]
    )
    write(pending.folder / "view.json", view)
    import hashlib

    pending.prepared["view_sha256"] = hashlib.sha256(
        (pending.folder / "view.json").read_bytes()
    ).hexdigest()
    write(pending.folder / "prepared.json", pending.prepared)
    before = snapshot(pending.root)
    result = pending.call(
        dict(
            kind="fields",
            fields=[
                "press_motion_constraints",
                "candidate_motion_columns",
                "current_eef",
                "validation_context",
            ],
        )
    )
    assert result["evidence"]["status"] == "ok"
    actual = result["data"]["fields"]
    assert actual["press_motion_constraints"]["status"] == "not_applicable"
    assert actual["candidate_motion_columns"]["value"] == ["exact"]
    assert actual["current_eef"]["status"] == "missing"
    assert actual["validation_context"]["status"] == "not_applicable"
    assert result["view_images"] == [] and snapshot(pending.root) == before


@pytest.mark.parametrize(
    "names",
    [
        [],
        ["current_eef"] * 2,
        ["object_gt"],
        ["../other"],
        [True],
        list(fields.FIELDS)[:7],
    ],
)
def test_fields_closed_selection_cannot_read_arbitrary_data(pending, names):
    result = pending.call(dict(kind="fields", fields=names))
    assert result["evidence"]["error"]["code"] == "invalid_fields"
    assert result["evidence"]["review_preserved"]


def prove_supplement(pending, packet):
    target = (
        pending.folder
        / "supplements"
        / packet["delivery"]["supplement_id"]
        / "transport.json"
    )
    body = json.loads(target.read_text())
    blocks = [dict(type="input_text", text=json.dumps(body["complete_packet"]))]
    blocks.extend(
        dict(
            type="input_image",
            image_url="data:image/png;base64,"
            + base64.b64encode(Path(item["path"]).read_bytes()).decode(),
        )
        for item in body["images"]
    )
    log = (
        pending.log if hasattr(pending, "log") else pending.root / "worker_public.jsonl"
    )
    with log.open("a") as output:
        from datetime import datetime, timezone

        output.write(
            json.dumps(
                dict(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    payload=dict(
                        type="custom_tool_call_output",
                        call_id="actual-evidence-view",
                        output=blocks,
                    ),
                )
            )
            + "\n"
        )
    binding = pending.root / "delegation/agents" / pending.thread / "actor_binding.json"
    value = json.loads(binding.read_text())
    write(binding, dict(value, session_path=str(log)))
    return body


def test_actual_public_strip_delivery_commits_recipient_reuse(transport):
    pending = transport
    first = wire.supplement(
        pending.root,
        pending.worker,
        pending.event["event_id"],
        pending.prepared["view_sha256"],
        dict(kind="history", steps=[1952], camera="cam_left_wrist"),
    )
    cache = (
        pending.root
        / "delegation/workers"
        / pending.worker
        / "evidence/context_0_0/context/image_receipts.json"
    )
    assert not cache.exists()  # Preparing the strip did not deliver it.
    body = prove_supplement(pending, first)
    next_packet = wire.supplement(
        pending.root,
        pending.worker,
        pending.event["event_id"],
        pending.prepared["view_sha256"],
        dict(kind="history", steps=[1951, 1952], camera="cam_left_wrist"),
    )
    assert cache.exists()
    receipt = json.loads(cache.read_text())
    assert receipt["episode_id"] == "this-episode" and receipt["generation"] == "0:0"
    assert len(receipt["images"]) == 1
    target = (
        pending.folder
        / "supplements"
        / next_packet["delivery"]["supplement_id"]
        / "transport.json"
    )
    selected = json.loads(target.read_text())["complete_packet"]["data"]["selections"][
        0
    ]
    assert selected["reader"]["actual_frames"] == [{"ack": 1951}]
    assert selected["reader"]["reuse_delivered_acks"] == [1952]
    assert (
        not (pending.folder / "staged.json").exists()
        and not (pending.native / "decision.json").exists()
    )


def test_prepared_but_unseen_strip_never_poisons_receipts(transport):
    pending = transport
    packet = wire.supplement(
        pending.root,
        pending.worker,
        pending.event["event_id"],
        pending.prepared["view_sha256"],
        dict(kind="history", steps=[1952], camera="cam_left_wrist"),
    )
    second = wire.supplement(
        pending.root,
        pending.worker,
        pending.event["event_id"],
        pending.prepared["view_sha256"],
        dict(kind="history", steps=[1951, 1952], camera="cam_left_wrist"),
    )
    assert not list(pending.root.glob("**/image_receipts.json"))
    target = (
        pending.folder
        / "supplements"
        / second["delivery"]["supplement_id"]
        / "transport.json"
    )
    frames = json.loads(target.read_text())["complete_packet"]["data"]["selections"][0][
        "reader"
    ]["actual_frames"]
    assert frames == [{"ack": 1951}, {"ack": 1952}]


@pytest.mark.parametrize("damage", ["sidecar", "source_rgb"])
def test_source_receipt_cannot_be_changed_after_strip_preparation(transport, damage):
    pending = transport
    packet = wire.supplement(
        pending.root,
        pending.worker,
        pending.event["event_id"],
        pending.prepared["view_sha256"],
        dict(kind="history", steps=[1952], camera="cam_left_wrist"),
    )
    body = prove_supplement(pending, packet)
    proof = body["images"][0]
    if damage == "sidecar":
        path = Path(proof["path"]).with_suffix(".png.sources.json")
        value = json.loads(path.read_text())
        value["source_images"] = []
        path.write_text(json.dumps(value))
    else:
        Path(proof["source_images"][0]["path"]).write_bytes(
            b"changed actual source RGB"
        )
    with pytest.raises(ValueError, match="source|Source"):
        wire.supplement(
            pending.root,
            pending.worker,
            pending.event["event_id"],
            pending.prepared["view_sha256"],
            dict(kind="fields", fields=["current_eef"]),
        )
    assert not list(pending.root.glob("**/image_receipts.json"))
