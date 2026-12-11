"""Bounded metadata reuse preserves full rules, constraints and actual pixels."""

import base64
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from event_trigger.launcher import bounded_delivery as wire, contract_view as contract
from event_trigger.launcher import path_presentation as paths, stage_summary_view as stages
from event_trigger.launcher.delegation import WORKER_INPUT_POLICY, WORKER_NAVIGATION_POLICY
from event_trigger.launcher.delegate_helper import worker_source
from event_trigger.paths import PROJECT_ROOT
from test_context_query_lifecycle import viewer
from test_compact_presentation import native_ticket


RESOURCES = (
    "context/eef_control.md",
    "context/skills/robot-hybrid-router/references/input-contract.md",
    "context/skills/robot-grasp-mix/gate.md",
    "context/skills/robot-grasp-mix/SKILL.md",
    "context/skills/robot-subtask-handoff/SKILL.md",
)


def guide_view(root):
    source = PROJECT_ROOT / "skills/hybrid-policy"
    text = "\n\n".join(
        "Source: "
        + str(root / "episode/agent" / name)
        + "\n"
        + (source / name).read_text()
        for name in RESOURCES
    )
    return dict(
        event=dict(
            event_id="local-0000",
            index=0,
            input_path=str(root / "events/local-0000/input.json"),
        ),
        input={},
        decision_contract={},
        presentation_guide="fixed protocol",
        standing_context=dict(input_guide=text),
        view_images=[],
    )


@pytest.mark.parametrize(
    "damage", [None, "headings_only", "truncated", "spoofed", "missing_section"]
)
def test_short_navigation_requires_every_exact_packaged_body_in_this_packet(
    tmp_path, damage
):
    view = guide_view(tmp_path)
    text = view["standing_context"]["input_guide"]
    if damage == "headings_only":
        text = "\n\n".join(
            "Source: " + str(tmp_path / "episode/agent" / name) + "\n"
            for name in RESOURCES
        )
    elif damage == "truncated":
        text = text[:-1]
    elif damage == "spoofed":
        text = text.replace(
            str(tmp_path / "episode/agent"), str(tmp_path / "wrong-workspace")
        )
    elif damage == "missing_section":
        text = text[text.index("Source:", 8) :]
    view["standing_context"]["input_guide"] = text
    before = deepcopy(view)
    packet = wire.visible(view)
    assert view == before
    assert wire.complete_instruction_guides(view) is (damage is None)
    assert packet["worker_policy"] == (
        WORKER_NAVIGATION_POLICY if damage is None else WORKER_INPUT_POLICY
    )
    assert paths.expand(packet)["standing_context"]["input_guide"] == text


def test_ordered_stage_table_keeps_same_labels_distinct_ids_and_unverified_provenance():
    cards = [
        dict(
            stage_instance=f"s{i}_idx{i}",
            at_ack=i + 1,
            completed_subtask="Press once.",
            accepted_successor="Press once.",
            record_id=f"stage_s{i}_idx{i}",
            **(
                dict(completion_basis="policy_trusted", effect_status="unverified")
                if i % 2
                else {}
            ),
        )
        for i in range(30)
    ]
    encoded = stages.compact(cards)
    assert encoded["format"] == "ordered_stage_table_v1"
    assert len(encoded["rows"]) == 30 and encoded["labels"] == ["Press once."]
    assert stages.expand(encoded) == cards
    assert stages.size(encoded) < stages.size(cards) / 2
    wrong = deepcopy(cards)
    wrong[0]["record_id"] = "independent-record"
    assert stages.compact(wrong) == wrong
    extended = deepcopy(cards)
    extended[0]["unrecognized_evidence"] = {"keep": True}
    assert stages.compact(extended) == extended
    assert stages.compact([cards[0]]) == [
        cards[0]
    ]  # No representation expansion for a small list.


def test_source_header_aliases_are_reversible_without_rewriting_prose_or_commands(
    tmp_path,
):
    base = str(tmp_path)
    original = dict(
        guide="Source: " + base + "/episode/agent/context/input.md\nFull rule text.\n",
        command="python " + base + "/helper.py",
        prose="Read " + base + "/notes.md",
        other="Source: " + base + "_other/file.md\nNot this episode.",
    )
    encoded = paths.compact(original, base)
    assert encoded["path_encoding"]["source_headers"]
    assert paths.expand(encoded) == original
    assert (
        encoded["command"] == original["command"]
        and encoded["prose"] == original["prose"]
    )
    collision = dict(original, literal="Source: @run/existing-literal\n")
    assert paths.compact(collision, base) == collision


def schema_with_arms(different=False):
    node = dict(
        type="object",
        properties=dict(value=dict(type="number", minimum=-1, maximum=1)),
        required=["value"],
        additionalProperties=False,
        description="Exact arm constraint. " * 10,
    )
    right = deepcopy(node)
    if different:
        right["description"] += "Different right-arm condition."
    branch = dict(
        type="object",
        properties=dict(mode=dict(type="string", enum=["eef"]), left=node, right=right),
        required=["mode", "left", "right"],
        additionalProperties=False,
    )
    return dict(
        type="object",
        properties=dict(decision=dict(anyOf=[branch])),
        required=["decision"],
        additionalProperties=False,
    )


@pytest.mark.parametrize("different", [False, True])
def test_short_content_type_ids_share_only_identical_full_definitions(different):
    native = schema_with_arms(different)
    compact, types, expanded = contract.compile_contract(native)
    fields = compact["modes"]["eef"]["fields"]
    assert (fields["left"] == fields["right"]) is not different
    assert (
        contract.decode_contract(compact, types)
        == expanded
        == contract.expanded(native)
    )
    assert set(fields) == {"left", "right"}
    assert all(len(name) == 8 for name in types)


def test_content_type_collision_blocks_delivery_instead_of_overwriting(monkeypatch):
    monkeypatch.setattr(
        contract, "type_identity", lambda prefix, value: prefix + "collision"
    )
    with pytest.raises(ValueError, match="identity collision"):
        contract.compile_contract(schema_with_arms(different=True))


def test_old_cached_type_names_can_coexist_with_new_immutable_ids():
    _, ticket = native_ticket()
    compact, types, native = contract.compile_contract(ticket.schema)
    union = dict(
        legacy_definition={"annotation": "Earlier delivered exact rule."}, **types
    )
    assert contract.decode_contract(compact, union) == native


@pytest.mark.parametrize(
    "damage",
    ["none", "null_preview", "empty_preview", "missing_role", "missing_camera"],
)
def test_generated_helper_matches_host_descriptor_default_semantics(tmp_path, damage):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for the generated helper")
    descriptor = dict(path="@run/current.png", camera="cam_high", role="current_rgb")
    if damage == "null_preview":
        descriptor["codex_preview"] = {"path": None}
    elif damage == "empty_preview":
        descriptor["codex_preview"] = {"path": ""}
    elif damage == "missing_role":
        descriptor.pop("role")
    elif damage == "missing_camera":
        descriptor.pop("camera")
    body = dict(
        event=dict(event_id="local-0000", index=0),
        input=dict(images=[descriptor]),
        decision_contract={},
        path_encoding=dict(base=str(tmp_path), prefix="@run/"),
    )
    raw = [
        dict(path=str(tmp_path / "current.png"), camera="cam_high", role="current_rgb")
    ]
    packets = wire.pages(body, "local-0000", "h" * 64, raw)
    expected = dict(
        body,
        delivery=dict(packets[-1]["delivery"], complete=True),
        view_images=wire.model_images(body, raw),
    )
    assert (expected["view_images"] == [dict(input_image=0)]) is (damage == "none")
    program = r"""
const memory=new Map(),load=k=>memory.get(k),store=(k,v)=>memory.set(k,v),outputs=[],used=[];
const text=x=>outputs.push(x),image=()=>{};
const packets=PACKETS;
const tools={exec_command:async({cmd})=>({exit_code:0,output:JSON.stringify(packets[Number(cmd.match(/--page (\d+)/)?.[1]||1)-1])}),
view_image:async({path})=>{used.push(path);return{image_url:'actual-pixels'};}};
(async()=>{await (SOURCE)();process.stdout.write(JSON.stringify({outputs,used}));})();
""".replace("PACKETS", json.dumps(packets)).replace(
        "SOURCE", worker_source(tmp_path, "worker-0000", "local-0000")
    )
    actual = json.loads(
        subprocess.run(
            [node, "-e", program],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    )
    assert wire.equal(actual["outputs"][0], expected)
    assert actual["used"] == [raw[0]["path"]]


def test_actual_generated_helper_and_public_proof_use_raw_paths_but_single_metadata(
    viewer, tmp_path
):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for the real generated helper")
    root, _, open_view, _ = viewer
    event, assignment, view = open_view(0)
    folder = root / "delegation/events" / event["event_id"]
    transport = json.loads((folder / "transport.json").read_text())
    prepared = json.loads((folder / "prepared.json").read_text())
    assert transport["complete_packet"]["view_images"] == [
        dict(input_image=i) for i in range(3)
    ]
    expanded = paths.expand(transport["complete_packet"])
    assert (
        wire.expand_model_images(expanded, expanded["view_images"])
        == view["view_images"]
    )
    packets = tmp_path / "packets.json"
    packets.write_text(json.dumps(transport["packets"]))
    program = r"""
const fs=require('fs'),memory=new Map(),load=k=>memory.get(k),store=(k,v)=>memory.set(k,v);
const packets=JSON.parse(fs.readFileSync(PACKETS)),outputs=[],images=[],paths=[];
const text=x=>outputs.push(x),image=x=>images.push(x);
const tools={exec_command:async({cmd})=>({exit_code:0,output:JSON.stringify(packets[Number(cmd.match(/--page (\d+)/)?.[1]||1)-1])}),
view_image:async({path})=>{paths.push(path);return{image_url:'data:image/png;base64,'+fs.readFileSync(path).toString('base64')};}};
(async()=>{await (SOURCE)();process.stdout.write(JSON.stringify({outputs,images,paths}));})();
""".replace("PACKETS", json.dumps(str(packets))).replace(
        "SOURCE", worker_source(root, assignment["worker_id"], event["event_id"])
    )
    script = tmp_path / "helper.js"
    script.write_text(program)
    actual = json.loads(
        subprocess.run(
            [node, str(script)], capture_output=True, text=True, check=True, timeout=15
        ).stdout
    )
    assert wire.equal(actual["outputs"][0], transport["complete_packet"])
    assert actual["paths"] == [item["path"] for item in prepared["images"]]
    assert all(path.startswith("/") for path in actual["paths"])
    blocks = [dict(type="input_text", text=wire.encoded(actual["outputs"][0]))]
    blocks += [dict(type="input_image", image_url=item) for item in actual["images"]]
    row = dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        payload=dict(
            type="custom_tool_call_output", call_id="actual-helper", output=blocks
        ),
    )
    log = root / "worker-public.jsonl"
    missing = deepcopy(row)
    missing["payload"]["output"].pop()
    log.write_text(json.dumps(missing) + "\n")
    with pytest.raises(wire.DeliveryIncomplete):
        wire.verify(root, event["event_id"], prepared)
    log.write_text(json.dumps(row) + "\n")
    assert wire.verify(root, event["event_id"], prepared)["pages"]
    wrong = deepcopy(row)
    altered = deepcopy(actual["outputs"][0])
    altered["view_images"][0]["input_image"] = 1
    wrong["payload"]["output"][0]["text"] = wire.encoded(altered)
    log.write_text(json.dumps(wrong) + "\n")
    with pytest.raises(ValueError, match="differs"):
        wire.verify(root, event["event_id"], prepared)
