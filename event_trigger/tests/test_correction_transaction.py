"""A zero-motion native validation retry stays with its original judgment worker."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from event_trigger.launcher import delegation as d
from event_trigger.launcher.local_channel import atomic
from event_trigger.paths import PROJECT_ROOT


ASSESSMENT = dict(
    current_subgoal="Inspect the unresolved press.",
    execution_status="uncertain",
    execution_evidence="No visible actuation fact is confirmed.",
    expected_next_intent="Observe the existing contact.",
    predicted_next_intent="A short candidate prefix remains under review.",
    intent_status="aligned",
    intent_evidence="This was a rejected pre-execution judgment, not an executed observation.",
    task_progress=dict(
        verified_completed=[],
        currently_attempting="Inspect the press.",
        remaining=["Verify actual actuation."],
    ),
)


@pytest.fixture
def correction(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    atomic(
        root / "config.json",
        dict(
            agent=dict(
                decision_mode="delegated_v2",
                delegation=dict(
                    worker_lifetime="bounded_window",
                    max_reviews_per_worker=12,
                    max_worker_input_tokens=64000,
                ),
            )
        ),
    )
    monkeypatch.setenv("CODEX_THREAD_ID", "coordinator")
    monkeypatch.setattr(d.DelegatedUsage, "refresh", lambda self: {})
    monkeypatch.setattr(
        d,
        "register",
        lambda root, role, worker_id=None: dict(
            thread_id=d.identity(), role=role, worker_id=worker_id
        ),
    )
    notes = root / "episode/agent/NOTES.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("Only already-executed facts.\n")
    images = []
    for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        path = root / "episode/rollout/observations/0000" / (camera + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("actual synthetic " + camera).encode())
        images.append(dict(camera=camera, path=str(path), role="current_rgb"))
    columns = ["action", "queue_index"] + [
        arm + "_" + field
        for arm in ("left", "right")
        for field in (
            *["native_EEF_delta_um_" + axis for axis in ("x", "y", "z")],
            *["nominal_center_delta_um_" + axis for axis in ("x", "y", "z")],
            *["rotation_delta_world_rotvec_mdeg_" + axis for axis in ("x", "y", "z")],
            "opening_command_ppm",
        )
    ]
    table = []
    for n in range(32):
        z = -3000 if n == 0 else 5000
        table.append(
            [n + 1, n, 0, 0, z, 0, 0, z, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1000000]
        )
    proposal = dict(
        proposal_id="exact-candidate",
        action_sha256="same-raw-command-hash",
        source_native_step=554,
        remaining_actions=32,
        execution_limit=32,
        candidate_motion_columns=columns,
        candidate_full_motion_table=table,
    )
    packet = dict(
        episode_id="one-scene",
        request_id="same-native-request",
        step_id=554,
        owner="system0",
        observation_path=str(
            root / "episode/rollout/observations/0000/observation.json"
        ),
        system05=dict(
            instance_id="same-stage",
            current_subtask="Press the button.",
            approved_completed_subtasks=[],
        ),
        mixed_control=dict(
            entry_step_id=527,
            goals=dict(left="press"),
            policy_execution_limit=32,
            correction_execution_limit=5,
        ),
        press_review=dict(states=dict(left="unloaded")),
        system0_proposal=proposal,
        current_state=[0] * 13 + [1],
        current_eef={
            arm: dict(
                position=[0, 0, z],
                quaternion_wxyz=[1, 0, 0, 0],
                gripper_opening_command=0 if arm == "left" else 1,
                frame="world",
                link="native_eef",
            )
            for arm, z in [("left", 1.0), ("right", 1.2)]
        },
        skill_route=dict(skill="robot-grasp-mix"),
        images=images,
    )
    atomic(Path(packet["observation_path"]), dict(images=images, step_id=554))
    from event_trigger.policy_agent.robodojo.skill.instruction_delivery import (
        SHARED,
        METHOD,
        CONDITIONAL,
    )

    for relative in (
        *SHARED,
        *CONDITIONAL,
        "context/skills/robot-grasp-mix/gate.md",
        METHOD["robot-grasp-mix"],
    ):
        source = PROJECT_ROOT / "skills/hybrid-policy" / relative
        destination = root / "episode/agent" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    schema = dict(
        type="object",
        properties=dict(
            decision=dict(
                type="object",
                properties=dict(
                    mode=dict(type="string", enum=["approve"]),
                    steps=dict(type="integer", minimum=1, maximum=32),
                ),
                required=["mode", "steps"],
                additionalProperties=False,
            )
        ),
        required=["decision"],
        additionalProperties=False,
    )
    schema["properties"]["decision"] = {"anyOf": [schema["properties"]["decision"]]}

    def make_event(index, value):
        folder = root / "events" / f"local-{index:04d}"
        atomic(folder / "input.json", value)
        atomic(folder / "schema.json", schema)
        event = dict(
            event_id=folder.name,
            index=index,
            request_id=value["request_id"],
            step_id=value["step_id"],
            input_path=str(folder / "input.json"),
            schema_path=str(folder / "schema.json"),
            input_sha256=d.sha(folder / "input.json"),
            context_generation=0,
            decision_path=str(folder / "decision.json"),
            delivered_path=str(folder / "delivered.json"),
        )
        atomic(folder / "event.json", event)
        atomic(root / "current_event.json", event)
        return event

    prior = make_event(0, packet)
    assigned = d.assign(root, prior)
    worker = assigned["worker_id"]
    active = d.read(root / "delegation/active_worker.json")
    active.update(
        thread_id="original-worker",
        reviews=12,
        accepted_event_ids=[prior["event_id"]],
        instruction_sent=[],
        memory_through=554,
        causal_anchor_sent=True,
    )
    atomic(root / "delegation/active_worker.json", active)
    slot = root / "delegation/agents/original-worker"
    atomic(
        slot / "usage_cursor.json",
        dict(provider_latest=dict(last=dict(input_tokens=64000))),
    )
    atomic(slot / "controller_token_usage.json", dict(context_compaction_generation=0))
    atomic(
        slot / "actor_binding.json",
        dict(thread_id="original-worker", worker_id=worker, role="decision_worker"),
    )
    folder = root / "delegation/events" / prior["event_id"]
    rejected = dict(
        mode="approve",
        steps=2,
        press_actions=dict(left="inspect"),
        assessment=deepcopy(ASSESSMENT),
        reason="Inspect; no new loading asserted.",
    )
    atomic(folder / "view.json", dict(input=packet))
    atomic(
        folder / "prepared.json",
        dict(
            worker_id=worker,
            thread_id="original-worker",
            event_id=prior["event_id"],
            input_sha256=prior["input_sha256"],
            view_sha256=d.sha(folder / "view.json"),
            images=[],
            native_compactions=0,
            instruction_after=[],
            prepared_at=datetime.now(timezone.utc).isoformat(),
        ),
    )
    atomic(
        folder / "staged.json",
        dict(
            event_id=prior["event_id"],
            worker_id=worker,
            worker_thread_id="original-worker",
            input_sha256=prior["input_sha256"],
            view_sha256=d.sha(folder / "view.json"),
            decision=rejected,
        ),
    )
    atomic(
        folder / "relayed.json",
        dict(
            event_id=prior["event_id"],
            worker_id=worker,
            staged_sha256=d.sha(folder / "staged.json"),
            coordinator_thread_id="coordinator",
        ),
    )
    atomic(prior["decision_path"], dict(decision=rejected))
    atomic(
        prior["delivered_path"],
        dict(
            event_id=prior["event_id"],
            worker_id=worker,
            coordinator_thread_id="coordinator",
            evidence_recipient_thread_id="original-worker",
            input_sha256=prior["input_sha256"],
        ),
    )
    controller = root / "private/controller/decision_0000.json"
    atomic(
        controller,
        dict(
            status="rejected_before_execution",
            turn_id=prior["event_id"],
            physical_before=554,
            physical_actions=0,
            ticket_sha256="unchanged-native-ticket",
            decision=rejected,
            bound_response=dict(
                rejected,
                request_id=packet["request_id"],
                proposal_id=proposal["proposal_id"],
            ),
            error="Unresolved unloaded press permits observation, not another descent; cite a proven failed attempt to retry",
        ),
    )
    retry = deepcopy(packet)
    retry["validation_correction"] = (
        "Unresolved unloaded press permits observation, not another descent. No action executed. Correct only these decision fields."
    )
    event = make_event(1, retry)
    return SimpleNamespace(
        root=root,
        prior=prior,
        event=event,
        packet=retry,
        original_packet=packet,
        worker=worker,
        active=active,
        rejected=rejected,
        controller=controller,
        make_event=make_event,
        notes=notes,
    )


@pytest.mark.parametrize("limit", ["reviews", "tokens", "both"])
def test_real_zero_motion_validation_retry_pins_worker_even_at_rotation_limit(
    correction, limit
):
    p = correction
    active = deepcopy(p.active)
    active["reviews"] = 12 if limit in ("reviews", "both") else 2
    atomic(p.root / "delegation/active_worker.json", active)
    atomic(
        p.root / "delegation/agents/original-worker/usage_cursor.json",
        dict(
            provider_latest=dict(
                last=dict(input_tokens=64000 if limit in ("tokens", "both") else 20000)
            )
        ),
    )
    before = p.notes.read_bytes()
    assignment = d.assign(p.root, p.event)
    assert assignment["worker_id"] == p.worker
    assert assignment["reuse_worker"] is True
    assert (
        d.read(p.root / "delegation/active_worker.json")["reviews"] == active["reviews"]
    )
    assert p.notes.read_bytes() == before
    assert not Path(p.event["decision_path"]).exists()
    assert not Path(p.event["delivered_path"]).exists()


@pytest.mark.parametrize("success", ["actual_ack", "zero_motion_transaction"])
def test_successful_transaction_releases_original_worker_rotation_pin(
    correction, success
):
    p = correction
    receipt = d.read(p.controller)
    receipt.update(
        status="completed",
        physical_after=558 if success == "actual_ack" else 554,
        physical_actions=4 if success == "actual_ack" else 0,
    )
    atomic(p.controller, receipt)
    packet = deepcopy(p.original_packet)
    packet["request_id"] = "new-native-request"
    if success == "actual_ack":
        packet["step_id"] = 558
        packet["system0_proposal"].update(
            proposal_id="fresh-candidate",
            action_sha256="fresh-raw-command-hash",
            source_native_step=558,
        )
    event = p.make_event(1, packet)
    assignment = d.assign(p.root, event)
    assert assignment["worker_id"] != p.worker and not assignment["reuse_worker"]
    assert d.read(p.root / "delegation/active_worker.json")["reviews"] == 0
    assert not Path(event["decision_path"]).exists()


@pytest.mark.parametrize(
    "damage",
    [
        "owner",
        "request",
        "candidate_id",
        "candidate_hash",
        "physical_ack",
        "semantic",
        "memory",
        "stage",
        "current_state",
        "current_eef",
        "uncertain_dispatch",
        "host_contract_error",
        "physical_action",
        "wrong_rejected_decision",
        "wrong_receipt_turn",
        "duplicate_receipt",
        "wrong_worker_thread",
    ],
)
def test_mismatched_or_uncertain_execution_cannot_be_labeled_zero_motion_correction(
    correction, damage
):
    p = correction
    from event_trigger.launcher.correction_context import correction_context

    packet = deepcopy(p.packet)
    receipt = d.read(p.controller)
    if damage == "owner":
        packet["owner"] = "gpt"
    elif damage == "request":
        packet["request_id"] = "another-native-request"
    elif damage == "candidate_id":
        packet["system0_proposal"]["proposal_id"] = "another-candidate"
    elif damage == "candidate_hash":
        packet["system0_proposal"]["action_sha256"] = "another-command-hash"
    elif damage == "physical_ack":
        packet["step_id"] = 555
    elif damage == "semantic":
        packet["semantic_version"] = 1
    elif damage == "memory":
        packet["memory_version"] = 1
    elif damage == "stage":
        packet["system05"]["instance_id"] = "another-stage"
    elif damage == "current_state":
        packet["current_state"][0] = 0.1
    elif damage == "current_eef":
        packet["current_eef"]["left"]["position"][2] -= 0.001
    elif damage == "uncertain_dispatch":
        receipt["status"] = "uncertain_do_not_replay"
    elif damage == "host_contract_error":
        receipt["status"] = "host_contract_error"
    elif damage == "physical_action":
        receipt.update(physical_actions=1, physical_after=555)
    elif damage == "wrong_rejected_decision":
        receipt["decision"] = dict(p.rejected, steps=3)
    elif damage == "wrong_receipt_turn":
        receipt["turn_id"] = "another-event"
    elif damage == "duplicate_receipt":
        atomic(p.controller.with_name("decision_9999.json"), receipt)
    else:
        prepared = p.root / "delegation/events/local-0000/prepared.json"
        atomic(prepared, dict(d.read(prepared), thread_id="another-worker-thread"))
    atomic(p.controller, receipt)
    event = p.make_event(1, packet)
    before = p.notes.read_bytes()
    with pytest.raises(ValueError):
        correction_context(p.root, event, p.active, packet)
    assert p.notes.read_bytes() == before
    assert not Path(event["decision_path"]).exists()
    assert not Path(event["delivered_path"]).exists()


def test_context_contains_complete_original_judgment_and_is_explicitly_unconfirmed(
    correction,
):
    p = correction
    from event_trigger.launcher.correction_context import correction_context

    before = p.notes.read_bytes()
    context = correction_context(p.root, p.event, p.active, p.packet)
    assert context["previous_event_id"] == p.prior["event_id"]
    assert (
        context["request_id"] == p.event["request_id"]
        and context["physical_step"] == 554
    )
    assert (
        context["physical_actions"] == 0
        and context["worker_thread_id"] == "original-worker"
    )
    assert context["rejected_decision"] == p.rejected
    assert context["decision_status"] == "rejected_before_execution_not_confirmed"
    assert "not accepted facts" in context["meaning"]
    assert context["error"] == d.read(p.controller)["error"]
    assert p.notes.read_bytes() == before


def test_actual_worker_view_delivers_rejected_judgment_and_current_motion_bound_once(
    correction, monkeypatch
):
    p = correction
    assignment = d.assign(p.root, p.event)
    monkeypatch.setenv("CODEX_THREAD_ID", "original-worker")
    before = p.notes.read_bytes()
    result = d.view(p.root, p.worker, p.event["event_id"])
    assert assignment["reuse_worker"] is True
    assert result["input"]["validation_context"]["rejected_decision"] == p.rejected
    assert (
        result["input"]["validation_context"]["decision_status"]
        == "rejected_before_execution_not_confirmed"
    )
    assert result["input"]["press_motion_constraints"]["status"] == "present"
    bound = result["input"]["press_motion_constraints"]["value"]["arms"]["left"]
    assert bound["maximum_renewed_descent_mm"] == 2
    assert bound["maximum_unedited_inspection_prefix"] == 0
    assert bound["first_violating_command"]["descent_from_current_mm"] == pytest.approx(
        3
    )
    assert (
        len(
            [image for image in result["view_images"] if image["role"] == "current_rgb"]
        )
        == 3
    )
    from event_trigger.launcher.motion_view import decode

    assert (
        decode(result["input"]["system0_proposal"]["motion"])
        == p.packet["system0_proposal"]["candidate_full_motion_table"]
    )
    assert p.notes.read_bytes() == before
    assert not Path(p.event["decision_path"]).exists()
    assert not Path(p.event["delivered_path"]).exists()
    assert not (p.root / "delegation/events/local-0001/staged.json").exists()


def test_press_bound_uses_real_native_fixed_point_table_without_unpublished_trajectory(
    correction,
):
    from event_trigger.launcher.correction_context import press_constraints

    p = correction
    assert "eef_trajectory" not in p.packet["system0_proposal"]
    bound = press_constraints(p.packet)
    assert bound is not None, (
        "Actual native/public packets expose the exact table, not eef_trajectory"
    )
    assert bound["proposal_id"] == p.packet["system0_proposal"]["proposal_id"]
    left = bound["arms"]["left"]
    assert left["maximum_renewed_descent_mm"] == 2
    assert left["maximum_unedited_inspection_prefix"] == 0
    assert left["first_violating_command"]["command"] == 1
    assert left["first_violating_command"]["descent_from_current_mm"] == pytest.approx(
        3
    )


def test_public_bounds_and_edit_feedback_follow_horizontal_loading(correction):
    from event_trigger.launcher.correction_context import press_constraints, edit_motion_feedback

    packet = deepcopy(correction.packet)
    packet["press_review"]["loading_directions"] = {"left": [1.0, 0.0, 0.0]}
    packet["current_eef"]["left"]["position"] = [-1.0, 0.0, 0.0]
    proposal = packet["system0_proposal"]
    columns = proposal["candidate_motion_columns"]
    for row in proposal["candidate_full_motion_table"]:
        ix = columns.index("left_native_EEF_delta_um_x")
        iz = columns.index("left_native_EEF_delta_um_z")
        row[ix], row[iz] = -row[iz], 0
    bound = press_constraints(packet)["arms"]["left"]
    assert bound["maximum_unedited_inspection_prefix"] == 0
    assert bound["first_violating_command"]["descent_from_current_mm"] == pytest.approx(
        3
    )
    feedback = edit_motion_feedback(
        packet,
        dict(
            mode="edit", steps=2, edit={"left": dict(delta_position=[0.002, 0.0, 0.0])}
        ),
    )["arms"]["left"]
    assert feedback["first_command_descent_from_current_mm"] == pytest.approx(4)
    assert feedback["end_offset_z_mm"] == pytest.approx(-2)


def test_press_motion_bound_checks_descent_from_highest_retreat_not_old_contact_low(
    correction,
):
    from event_trigger.launcher.correction_context import press_constraints

    p = correction
    packet = deepcopy(p.packet)
    # All poses remain above the current1m reference, but command4 descends
    # 2.1mm from the reviewed10mm retreat peak and is not an inspect prefix.
    packet["system0_proposal"]["eef_trajectory"] = [
        dict(left=dict(position=[0, 0, z]), right=dict(position=[0, 0, 1.2]))
        for z in [1.001, 1.010, 1.009, 1.0079]
    ]
    bound = press_constraints(packet)["arms"]["left"]
    assert bound["maximum_unedited_inspection_prefix"] == 3
    assert bound["first_violating_command"]["command"] == 4
    assert bound["first_violating_command"]["descent_from_highest_mm"] == pytest.approx(
        2.1
    )
    assert bound["maximum_renewed_descent_mm"] == 2


@pytest.mark.parametrize(
    "delta_um,allowed", [(-1999, True), (-2000, False), (-2001, False)]
)
def test_fixed_point_press_boundary_reports_half_um_uncertainty_conservatively(
    correction, delta_um, allowed
):
    from event_trigger.launcher.correction_context import press_constraints

    packet = deepcopy(correction.packet)
    table = packet["system0_proposal"]["candidate_full_motion_table"]
    for row in table:
        row[4] = row[7] = delta_um
    bound = press_constraints(packet)["arms"]["left"]
    assert bound["coordinate_rounding_bound_um"] == 0.5
    assert bound["maximum_unedited_inspection_prefix"] == (32 if allowed else 0)
    assert (bound["first_violating_command"] is None) is allowed


def test_exact_native_float_two_mm_boundary_remains_allowed(correction):
    from event_trigger.launcher.correction_context import press_constraints

    packet = deepcopy(correction.packet)
    packet["system0_proposal"]["eef_trajectory"] = [
        dict(left=dict(position=[0, 0, 1.0 - 0.002]), right=dict(position=[0, 0, 1.2]))
        for _ in range(4)
    ]
    bound = press_constraints(packet)["arms"]["left"]
    assert bound["maximum_renewed_descent_mm"] == 2
    assert bound["coordinate_rounding_bound_um"] == 0
    assert bound["maximum_unedited_inspection_prefix"] == 4
    assert bound["first_violating_command"] is None


def test_only_unloaded_press_arm_gets_mechanical_constraint(correction):
    from event_trigger.launcher.correction_context import press_constraints

    packet = deepcopy(correction.packet)
    packet["press_review"]["states"] = {"left": "loaded", "right": "unloaded"}
    bound = press_constraints(packet)
    assert set(bound["arms"]) == {"right"}
    assert bound["arms"]["right"]["maximum_unedited_inspection_prefix"] == 32
    assert "not proof" in bound["meaning"]


def test_feedback_includes_other_reviewed_arm_that_native_guard_checks(correction):
    from event_trigger.engine.press_cycles import validate
    from event_trigger.launcher.correction_context import press_constraints

    packet = deepcopy(correction.packet)
    packet["press_review"]["states"] = {"right": "unloaded"}
    packet["mixed_control"] = dict(goals={"left": "press"})
    left = packet["current_eef"]["left"]["position"][2]
    right = packet["current_eef"]["right"]["position"][2]
    packet["system0_proposal"]["eef_trajectory"] = [
        dict(
            left=dict(position=[0, 0, left - 0.00455]),
            right=dict(position=[0, 0, right + 0.003]),
        )
    ]
    bound = press_constraints(packet)
    assert bound["arms"]["right"]["maximum_unedited_inspection_prefix"] == 1
    assert bound["arms"]["left"]["maximum_unedited_inspection_prefix"] == 0
    assert bound["maximum_unedited_inspection_prefix"] == 0
    with pytest.raises(ValueError, match="Unresolved unloaded press"):
        validate(
            {"right": dict(end=2, low_z=right - 0.01)},
            packet,
            dict(mode="approve", steps=1, press_actions={"right": "inspect"}),
        )


def test_unattempted_arm_feedback_matches_current_height_only_guard(correction):
    from event_trigger.engine.press_cycles import validate
    from event_trigger.launcher.correction_context import press_constraints

    packet = deepcopy(correction.packet)
    packet["press_review"]["states"] = {"right": "unloaded"}
    packet["mixed_control"] = dict(goals={"left": "press"})
    left = packet["current_eef"]["left"]["position"][2]
    right = packet["current_eef"]["right"]["position"][2]
    packet["system0_proposal"]["eef_trajectory"] = [
        dict(left=dict(position=[0, 0, z]), right=dict(position=[0, 0, right]))
        for z in [left + 0.010, left + 0.005]
    ]
    assert press_constraints(packet)["maximum_unedited_inspection_prefix"] == 2
    validate(
        {"right": dict(end=2, low_z=right - 0.01)},
        packet,
        dict(mode="approve", steps=2, press_actions={"right": "inspect"}),
    )


def test_assignment_and_view_attach_local_context_without_an_extra_external_call(
    correction, monkeypatch
):
    import subprocess

    p = correction

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Correction context must be local metadata, not another process/model request"
        )

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    d.assign(p.root, p.event)
    monkeypatch.setenv("CODEX_THREAD_ID", "original-worker")
    result = d.view(p.root, p.worker, p.event["event_id"])
    assert result["input"]["validation_context"]["rejected_decision"] == p.rejected
    assert p.notes.read_text() == "Only already-executed facts.\n"


@pytest.mark.parametrize(
    "steps,first_offset,descent", [(2, 15.0, 2.203), (5, 6.0, 11.203)]
)
def test_rejected_edit_reports_actual_interpolated_first_descent(
    correction, steps, first_offset, descent
):
    from event_trigger.launcher.correction_context import edit_motion_feedback
    from event_trigger.engine.press_cycles import positions, validate

    packet = deepcopy(correction.packet)
    packet["current_eef"]["left"]["position"][2] = 0.978912353515625
    table = packet["system0_proposal"]["candidate_full_motion_table"]
    for row in table:
        row[4] = -17203
    decision = dict(
        mode="edit",
        steps=steps,
        press_actions={"left": "inspect"},
        edit={
            arm: dict(delta_position=[0.035, 0, 0.03] if arm == "left" else [0, 0, 0])
            for arm in ("left", "right")
        },
    )
    original = deepcopy(packet)
    feedback = edit_motion_feedback(packet, decision)
    left = feedback["arms"]["left"]
    assert left["first_command_offset_z_mm"] == pytest.approx(first_offset)
    assert left["first_command_descent_from_current_mm"] == pytest.approx(descent)
    assert left["coordinate_rounding_bound_um"] == 0.5
    assert packet == original
    packet["system0_proposal"]["eef_trajectory"] = [
        {
            arm: dict(
                position=[
                    0,
                    0,
                    packet["current_eef"][arm]["position"][2]
                    + (-0.017203 if arm == "left" else 0),
                ]
            )
            for arm in ("left", "right")
        }
        for _ in range(32)
    ]
    exact = edit_motion_feedback(packet, decision)["arms"]["left"]
    assert exact["target_z_m"] == pytest.approx(
        [p[2] for p in positions(packet, decision, "left")]
    )
    assert exact["coordinate_rounding_bound_um"] == 0
    with pytest.raises(ValueError, match="Unresolved unloaded press"):
        validate({"left": {"end": 280, "low_z": 0.9}}, packet, decision)


def test_edit_feedback_does_not_fabricate_outcome_for_other_decisions(correction):
    from event_trigger.launcher.correction_context import edit_motion_feedback

    assert (
        edit_motion_feedback(correction.packet, {"mode": "approve", "steps": 2}) is None
    )
