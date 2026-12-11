from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from event_trigger.launcher.contract_view import compile_contract, decode_contract, expanded
from event_trigger.launcher.local_channel import atomic
from event_trigger.launcher.presentation import present
from event_trigger.launcher.motion_view import encode, decode, mechanics
from event_trigger.launcher.actor_helper_v2 import source
from event_trigger.launcher.delivery_audit import audit_run, visible_deliveries
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket, digest
from support import composition, assessment


def native_ticket():
    packet = dict(
        episode_id="synthetic",
        request_id="current",
        step_id=1,
        owner="system0",
        remaining_steps=20,
        allowed_decisions=["approve", "edit", "eef"],
        current_state=[0.0] * 14,
        observation_path="public-observation.json",
        current_eef={
            arm: dict(position=[0.0, 0.0, 0.3], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
            for arm in ("left", "right")
        },
        system05=dict(
            instance_id="same-goal", committed_idx=0, current_subtask="Approach"
        ),
        system0_proposal=dict(
            execution_limit=4,
            proposal_id="exact-candidate",
            action_sha256="exact-actions",
        ),
    )
    return packet, DecisionTicket(packet, composition().tool_specs("gpt_only"))


def packet_at(root, index, data, schema, generation=0):
    event_id = "local-" + str(index).zfill(4)
    folder = root / "events" / event_id
    folder.mkdir(parents=True)
    atomic(folder / "input.json", data)
    atomic(folder / "schema.json", schema)
    event = dict(
        event_id=event_id,
        index=index,
        step_id=data["step_id"],
        context_generation=generation,
        input_path=str(folder / "input.json"),
        schema_path=str(folder / "schema.json"),
        input_sha256=digest(data),
    )
    atomic(folder / "event.json", event)
    return dict(
        event=event,
        input=data,
        decision_schema=schema,
        context_generation=generation,
        decision_contracts=[],
        view_images=[],
    )


def acknowledge(root, packet):
    event = packet["event"]
    atomic(
        root / "events" / event["event_id"] / "delivered.json",
        dict(event_id=event["event_id"], input_sha256=event["input_sha256"]),
    )


def test_public_actor_defaults_to_the_same_verified_view_without_a_flag(
    tmp_path, monkeypatch, capsys
):
    from event_trigger.launcher import latest, local_actor

    data, ticket = native_ticket()
    raw = packet_at(tmp_path, 0, data, ticket.schema)
    monkeypatch.setattr(local_actor, "bind_actor", lambda *a, **kw: None)
    monkeypatch.setattr(local_actor, "wait_event", lambda *a, **kw: raw)
    for flags in ([], ["--compact"]):
        latest.main(["actor", "--run", str(tmp_path), *flags])
        visible = json.loads(capsys.readouterr().out)
        assert visible["presentation_version"] == "actor_view_v2"
        assert "decision_schema" not in visible
        assert decode_contract(
            visible["decision_contract"], visible["types_added"]
        ) == expanded(ticket.schema)
        assert visible["input"]["request_id"] == data["request_id"]


def test_actual_public_delivery_audit_rejects_missing_images_and_omitted_contract(
    tmp_path,
):
    packet, ticket = native_ticket()
    raw = packet_at(tmp_path, 0, packet, ticket.schema)
    rendered = present(tmp_path, raw)
    acknowledge(tmp_path, raw)
    present(tmp_path, {"finished": True})
    log = tmp_path / "actor-session.jsonl"
    atomic(tmp_path / "actor_binding.json", dict(session_path=str(log)))
    atomic(tmp_path / "result.json", dict(native_success=False))
    public = {
        key: rendered[key]
        for key in (
            "event",
            "input",
            "decision_contract",
            "standing_context",
            "types_added",
            "presentation_guide",
        )
        if key in rendered
    }

    def write(value, extra=()):
        row = dict(
            type="response_item",
            payload=dict(
                type="custom_tool_call_output",
                output=[dict(type="input_text", text=json.dumps(value)), *extra],
            ),
        )
        # Private reasoning cannot supply a missing public delivery.
        hidden = dict(
            type="response_item",
            payload=dict(type="reasoning", text=json.dumps(public)),
        )
        log.write_text(json.dumps(hidden) + "\n" + json.dumps(row) + "\n")

    write(public)
    assert len(visible_deliveries(log)) == 1
    assert audit_run(tmp_path)["ok"]
    write(public, [dict(type="input_image", image_url="metadata-only")])
    assert not audit_run(tmp_path)["ok"]
    broken = deepcopy(public)
    broken["decision_contract"] = {}
    write(broken)
    assert not audit_run(tmp_path)["ok"]


def test_real_native_ticket_constraints_and_bound_execution_are_identical():
    packet, ticket = native_ticket()
    contract, types, native = compile_contract(ticket.schema)
    assert decode_contract(contract, types) == expanded(ticket.schema) == native
    assert "One helper argument" in contract["submit"]
    assert "Host supplies envelope and identity bindings" in contract["submit"]
    decision = dict(
        mode="approve",
        reason="Synthetic aligned candidate",
        steps=4,
        assessment=assessment(),
    )
    decision["assessment"]["intent_status"] = "aligned"
    decision["assessment"]["execution_status"] = "progressing"
    branch = native["properties"]["decision"]["anyOf"][0]
    if "press_arms" in branch["required"]:
        decision["press_arms"] = []
    one = ticket.bind(deepcopy(decision), deepcopy(packet))
    two = DecisionTicket(deepcopy(packet), composition().tool_specs("gpt_only")).bind(
        deepcopy(decision), deepcopy(packet)
    )
    assert one == two
    invalid = deepcopy(decision)
    invalid["steps"] = 5
    with pytest.raises(Exception):
        DecisionTicket(packet, composition().tool_specs("gpt_only")).bind(
            invalid, packet
        )


def test_schema_forms_notes_and_unknown_keywords_are_preserved():
    fields = dict(
        mode=dict(type="string", enum=["approve"]),
        steps=dict(type="integer", minimum=1, maximum=32),
        reason=dict(type="string", minLength=1),
    )
    base = dict(
        type="object",
        properties=fields,
        required=list(fields),
        additionalProperties=False,
    )
    extra = deepcopy(base)
    extra["properties"]["interaction_outcome"] = dict(
        type="number",
        exclusiveMinimum=0,
        description="Keep an unknown validation keyword unchanged. " * 5,
    )
    extra["required"].append("interaction_outcome")
    schema = dict(
        type="object",
        properties=dict(decision=dict(anyOf=[extra, base])),
        required=["decision"],
        additionalProperties=False,
    )
    contract, types, native = compile_contract(schema)
    assert decode_contract(contract, types) == schema == native
    assert contract["modes"]["approve"]["forms"] == [
        {},
        {"omit": ["interaction_outcome"]},
    ]


@pytest.mark.parametrize(
    "allowed",
    [
        ["keep_system0", "approve", "edit", "eef"],
        ["approve", "keep_system0", "edit"],
        ["approve", "edit", "eef"],
    ],
)
def test_compact_and_full_approval_modes_keep_exact_native_alternative_order(allowed):
    packet, _ = native_ticket()
    packet["allowed_decisions"] = allowed
    ticket = DecisionTicket(packet, composition().tool_specs("gpt_only"))
    before = deepcopy(ticket.schema)
    contract, types, native = compile_contract(ticket.schema)
    assert decode_contract(contract, types) == expanded(before) == native
    assert ticket.schema == before
    # The motion verdict and all evidence-bearing alternatives round-trip.
    for mode in set(allowed) & {"approve", "keep_system0"}:
        fields = [
            branch["properties"].get("assessment", {}).get("required", [])
            for branch in native["properties"]["decision"]["anyOf"]
            if branch["properties"]["mode"]["enum"] == [mode]
        ]
        assert {len(value) for value in fields} == {0, 4, 5, 8}
    assert ("branch_order" in contract) == ("keep_system0" in allowed)


@pytest.mark.parametrize("bad_order", [[0, 0], [99], [True], "0"])
def test_readable_contract_rejects_incomplete_or_duplicate_branch_order(bad_order):
    _, ticket = native_ticket()
    contract, types, _ = compile_contract(ticket.schema)
    contract["branch_order"] = bad_order
    with pytest.raises(ValueError, match="Invalid native branch order"):
        decode_contract(contract, types)


def test_repeated_optional_forms_are_delivered_once_and_restore_every_native_choice(
    tmp_path,
):
    data, ticket = native_ticket()
    base = expanded(ticket.schema)["properties"]["decision"]["anyOf"][0]
    variants = [base]
    for key in ("optional_intent", "optional_outcome", "optional_successor"):
        added = []
        for variant in variants:
            supplied = deepcopy(variant)
            supplied["properties"][key] = {"type": "boolean"}
            supplied["required"].append(key)
            added.extend([supplied, variant])
        variants = added
    schema = dict(
        type="object",
        properties=dict(decision=dict(anyOf=variants)),
        required=["decision"],
        additionalProperties=False,
    )
    first = packet_at(tmp_path, 0, data, schema)
    view = present(tmp_path, first)
    forms = view["decision_contract"]["modes"]["approve"]["forms"]
    assert isinstance(forms, str) and forms.startswith("@f")
    assert len(view["types_added"][forms[1:]]["forms"]) == len(variants)
    assert decode_contract(view["decision_contract"], view["types_added"]) == schema
    assert present(tmp_path, first)["types_added"] == view["types_added"]
    acknowledge(tmp_path, first)
    second = packet_at(tmp_path, 1, dict(data, step_id=2), schema)
    again = present(tmp_path, second)
    assert forms[1:] not in again.get("types_added", {})
    assert decode_contract(again["decision_contract"], view["types_added"]) == schema
    reset = packet_at(tmp_path, 2, dict(data, step_id=3), schema, generation=1)
    fresh = present(tmp_path, reset)
    assert forms[1:] in fresh["types_added"]
    assert decode_contract(fresh["decision_contract"], fresh["types_added"]) == schema


@pytest.mark.parametrize("stationary", [False, True])
def test_all_32_command_values_and_indexes_round_trip(stationary):
    columns = ["action", "queue_index"] + [
        arm + "_" + field
        for arm in ("left", "right")
        for field in (
            "native_EEF_delta_um_x",
            "native_EEF_delta_um_y",
            "native_EEF_delta_um_z",
            "nominal_center_delta_um_x",
            "nominal_center_delta_um_y",
            "nominal_center_delta_um_z",
            "rotation_delta_world_rotvec_mdeg_x",
            "rotation_delta_world_rotvec_mdeg_y",
            "rotation_delta_world_rotvec_mdeg_z",
            "opening_command_ppm",
        )
    ]
    table = [
        [i + 1, i + 7, *[j if stationary else i * i - j * 17 for j in range(20)]]
        for i in range(32)
    ]
    before = deepcopy(table)
    value = encode(table, columns)
    assert decode(value) == before == table
    assert value["count"] == 32
    guide = mechanics(value, [0.0] * 14)
    assert set(guide) == {"left", "right"}
    assert not any(
        k in str(guide) for k in ("aligned", "success", "acquired", "released", "safe")
    )


def test_delivery_cache_requires_prior_successful_text_and_image_ack(tmp_path):
    data, ticket = native_ticket()
    data.update(
        control_contract=dict(rule="Same complete rule"),
        evidence_delivery=dict(input_id="input-1"),
    )
    first = packet_at(tmp_path, 0, data, ticket.schema)
    view = present(tmp_path, first)
    assert (
        view["types_added"] and view["standing_context"] and view["presentation_guide"]
    )
    assert "decision_schema" not in view and "root_updates" not in json.dumps(view)
    cache = json.loads((tmp_path / "presentation/delivery_cache.json").read_text())
    assert cache["committed"]["types"] == {}
    repeated = present(tmp_path, first)
    assert repeated["types_added"] == view["types_added"]
    acknowledge(tmp_path, first)
    second_data = deepcopy(data)
    second_data.update(step_id=2, evidence_delivery=dict(input_id="input-2"))
    second_data["control_contract"] = dict(evidence_ref="input-1#/control_contract")
    second = packet_at(tmp_path, 1, second_data, ticket.schema)
    after = present(tmp_path, second)
    assert "types_added" not in after and "presentation_guide" not in after
    assert "standing_context" not in after
    assert (tmp_path / "events/local-0000/presentation_ack.json").is_file()
    receipt = json.loads(
        (tmp_path / "events/local-0001/presentation_receipt.json").read_text()
    )
    assert (
        receipt["native_constraints_equal"]
        and receipt["complete_current_evidence_equal"]
    )
    assert receipt["candidate_commands_equal"] and not receipt["model_history_pruned"]
    acknowledge(tmp_path, second)
    present(tmp_path, dict(finished=True, result=dict(native_success=False)))
    assert (tmp_path / "events/local-0001/presentation_ack.json").is_file()


def test_context_reset_redelivers_types_and_never_reads_old_context_reference(tmp_path):
    data, ticket = native_ticket()
    data["evidence_delivery"] = dict(input_id="input-1")
    first = packet_at(tmp_path, 0, data, ticket.schema)
    present(tmp_path, first)
    acknowledge(tmp_path, first)
    new = packet_at(tmp_path, 1, data, ticket.schema, generation=1)
    view = present(tmp_path, new)
    assert view["types_added"] and view["presentation_guide"]
    bad_data = deepcopy(data)
    bad_data.update(evidence_delivery=dict(input_id="input-2"))
    bad_data["current_state"] = dict(evidence_ref="old-input#/current_state")
    bad = packet_at(tmp_path, 2, bad_data, ticket.schema, generation=1)
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        present(tmp_path, bad)
    assert not (tmp_path / "events/local-0002/decision.json").exists()


@pytest.mark.parametrize(
    "fail_image,transport_error", [(False, False), (True, False), (False, True)]
)
def test_helper_batches_all_views_and_cannot_replay_uncertain_dispatch(
    tmp_path, fail_image, transport_error
):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to execute the fixed adapter")
    program = (
        """const state=new Map(),emitted=[],waits=[];let calls=0;
const load=k=>state.get(k),store=(k,v)=>state.set(k,v),text=v=>emitted.push(v),image=v=>emitted.push({image:v});
const tools={exec_command:async a=>{calls++;waits.push(a.yield_time_ms);return {session_id:0,output:""}},
write_stdin:async a=>{waits.push(a.yield_time_ms);return {exit_code:ERROR?1:0,output:ERROR?"uncertain":JSON.stringify({
event:{event_id:"local-0001",index:1},input:{step_id:1},presentation_version:"actor_view_v2",decision_contract:{modes:{}},view_images:[{path:"left"},{path:"right"}]})}},
view_image:async a=>{if(FAIL&&a.path==="right")throw Error("image failed");return {image_url:a.path}}};
store("hybrid_actor_event",{run:RUN,event_id:"local-0000",delivered:true});const step=SOURCE;
(async()=>{let error=null,replay=null;try{await step({mode:"approve",steps:2})}catch(e){error=e.message}
if(error){try{await step({mode:"approve",steps:2})}catch(e){replay=e.message}}
console.log(JSON.stringify({calls,waits,emitted,error,replay,state:load("hybrid_actor_event")}))})()
""".replace("RUN", json.dumps(str(tmp_path)))
        .replace("SOURCE", source(tmp_path))
        .replace("ERROR", json.dumps(transport_error))
        .replace("FAIL", json.dumps(fail_image))
    )
    result = subprocess.run(
        [node, "-e", program], capture_output=True, text=True, check=True
    )
    value = json.loads(result.stdout)
    assert value["calls"] == 1 and value["waits"] == [30000, 60000]
    if fail_image or transport_error:
        assert value["error"] and value["replay"] and not value["state"]["delivered"]
        assert value["emitted"] == []
    else:
        assert value["error"] is None and len(value["emitted"]) == 3
        assert value["state"]["delivered"]
