"""Delegated default history is bounded; exact selected details need real transport."""

from copy import deepcopy
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from event_trigger.launcher import bounded_delivery as wire, evidence_api as api
from event_trigger.launcher import execution_segment_view as segments, path_presentation as paths
from event_trigger.launcher.local_channel import atomic
from event_trigger.launcher.worker_bootstrap import task, script
from event_trigger.launcher.delegation import WORKER_INPUT_POLICY
from event_trigger.launcher.delegate_helper import worker_source
from event_trigger.paths import PROJECT_ROOT
from test_delivery_capacity_metadata import guide_view
from test_evidence_api import pending, sha
from test_evidence_transport import transport, public_receipt, supplement


def rows(count, start=0):
    pose = dict(
        left=dict(
            position=[0.1, -0.2, 0.987654321],
            quaternion_wxyz=[0.707106781, 0.0, 0.707106781, 0.0],
            gripper_opening_command=0.0,
        ),
        right=dict(
            position=[0.3, -0.4, 0.912345678],
            quaternion_wxyz=[0.707106781, 0.0, 0.0, 0.707106781],
            gripper_opening_command=1.0,
        ),
    )
    return [
        dict(
            decision=i,
            start_tick=start + i,
            end_tick=start + i + 1,
            executed_steps=1,
            source="SYSTEM0_POLICY" if i % 2 == 0 else "RULE_EEF",
            source_detail="keep_system0" if i % 2 == 0 else "operator_rule",
            execution_path=f"/same-episode/execution_{i:03d}.npz",
            terminal=False,
            before_eef=deepcopy(pose),
            after_eef=deepcopy(pose),
            simulation_duration_s=0.24,
            response=dict(
                mode="operator_rule",
                reason="Actual acknowledged operation.",
                steps=1,
                target=deepcopy(pose),
            ),
        )
        for i in range(count)
    ]


def set_source(p, values):
    """Maintain all existing immutable native/view/recipient bindings in the fixture."""
    packet = json.loads(Path(p.event["input_path"]).read_text())
    packet["new_execution_segments"] = deepcopy(values)
    atomic(Path(p.event["input_path"]), packet)
    p.event["input_sha256"] = sha(Path(p.event["input_path"]))
    atomic(p.native / "event.json", p.event)
    atomic(p.root / "current_event.json", p.event)
    assignment = json.loads((p.folder / "assignment.json").read_text())
    assignment["input_sha256"] = p.event["input_sha256"]
    atomic(p.folder / "assignment.json", assignment)
    view = json.loads((p.folder / "view.json").read_text())
    view["event"] = {key: p.event[key] for key in ("event_id", "index", "input_path")}
    view["input"]["new_execution_segments"] = deepcopy(values)
    view["worker_binding"] = dict(
        event_id=p.event["event_id"],
        worker_id=p.worker,
        thread_id=p.thread,
        input_sha256=p.event["input_sha256"],
        native_compactions=0,
    )
    atomic(p.folder / "view.json", view)
    p.prepared.update(
        input_sha256=p.event["input_sha256"], view_sha256=sha(p.folder / "view.json")
    )
    atomic(p.folder / "prepared.json", p.prepared)
    receipt = json.loads((p.native / "presentation_receipt.json").read_text())
    receipt["native_input_sha256"] = p.event["input_sha256"]
    atomic(p.native / "presentation_receipt.json", receipt)
    p.view = view
    return view


def test_default_packet_growth_is_counts_only_for_1_6_32_256_segments(tmp_path):
    sizes = []
    for count in (1, 6, 32, 256):
        view = guide_view(tmp_path)
        original = rows(count)
        preserved = dict(
            current_state=[1, 2, 3],
            current_eef={"left": "measured"},
            system0_proposal={
                "motion": {"count": 32, "rows": [[i] * 22 for i in range(32)]}
            },
            mixed_control={"press_stroke": {"left": {"state": "unloaded"}}},
            press_motion_constraints={
                "status": "present",
                "value": "Exact native constraints",
            },
        )
        view["input"] = dict(preserved, new_execution_segments=original)
        view["worker_binding"] = dict(
            worker_id="worker-0002", thread_id="recipient", input_sha256="i" * 64
        )
        before = deepcopy(view)
        visible = wire.visible(view)
        packet = dict(visible, delivery={"complete": True}, view_images=[])
        wire.check_capacity(packet)
        sizes.append(len(wire.encoded(packet)))
        expanded = paths.expand(visible)
        index = expanded["input"]["new_execution_segments"]
        assert view == before
        assert index["details_not_inlined"] and index["segment_count"] == count
        assert (
            index["ack_range"] == [1, count]
            and index["executed_steps"] == count
            and index["contiguous"]
        )
        assert index["source_counts"]["SYSTEM0_POLICY"]["segments"] == (count + 1) // 2
        assert index["source_counts"]["RULE_EEF"]["executed_steps"] == count // 2
        assert segments.restore(index, view) == original
        for key, value in preserved.items():
            assert expanded["input"][key] == value
        assert "before_eef" not in wire.encoded(index) and "target" not in index
        recovered = []
        for first in range(0, count, 6):
            detail = segments.record(
                view, segments.record_id(view), [first, min(first + 5, count - 1)]
            )
            recovered.extend(detail["value"])
        assert recovered == original
    # Only decimal count widths and fixed hashes change, not one item per segment.
    assert max(sizes) - min(sizes) < 40


def test_summary_has_explicit_empty_unknown_source_and_discontinuous_semantics(
    tmp_path,
):
    view = guide_view(tmp_path)
    view["input"]["new_execution_segments"] = []
    empty = segments.summary(view)
    assert empty["segment_count"] == 0 and empty["ack_range"] is None
    values = rows(2)
    values[1].update(start_tick=5, end_tick=6, source="new_native_source")
    view["input"]["new_execution_segments"] = values
    index = segments.summary(view)
    assert (
        index["ack_range"] == [1, 6]
        and index["executed_steps"] == 2
        and not index["contiguous"]
    )
    assert index["source_counts"]["other"] == dict(segments=1, executed_steps=1)
    assert segments.restore(index, view)[1]["source"] == "new_native_source"


@pytest.mark.parametrize("damage", ["hash", "recipient", "event", "value"])
def test_original_field_resolution_rejects_changed_source_or_binding(tmp_path, damage):
    view = guide_view(tmp_path)
    view["input"]["new_execution_segments"] = rows(6)
    view["worker_binding"] = dict(worker_id="worker-0002", thread_id="actual-recipient")
    index = segments.summary(view)
    if damage == "hash":
        index["detail_reference"]["sha256"] = "0" * 64
    elif damage == "recipient":
        view["worker_binding"]["thread_id"] = "other-recipient"
    elif damage == "event":
        view["event"]["event_id"] = "local-0001"
    else:
        view["input"]["new_execution_segments"][0]["response"]["reason"] = "Changed"
    with pytest.raises(ValueError, match="exact public source"):
        segments.restore(index, view)


@pytest.mark.parametrize("count", [1, 6, 32, 256])
def test_existing_fields_and_record_queries_return_exact_original_segments(
    pending, count
):
    p = pending
    original = rows(count, start=1000)
    view = set_source(p, original)
    identifier = segments.record_id(view)
    result = p.call(
        dict(kind="record", record_id=identifier, segment_range=[0, min(count - 1, 5)])
    )
    assert result["evidence"]["status"] == "ok"
    assert result["data"]["value"] == original[:6]
    assert (
        result["data"]["detail_reference"] == segments.summary(view)["detail_reference"]
    )
    assert not result["data"]["details_not_inlined"]
    full = p.call(dict(kind="fields", fields=["new_execution_segments"]))
    if count == 256:
        assert (
            full["evidence"]["error"]["code"] == "response_too_large"
            and full["data"] is None
        )
    else:
        assert full["data"]["fields"]["new_execution_segments"]["value"] == original
    assert not (p.native / "decision.json").exists()
    assert json.loads((p.folder / "view.json").read_text()) == view


@pytest.mark.parametrize(
    "query_request,code",
    [
        ({"record_id": "execution_segments_local-0000"}, "invalid_segment_record"),
        (
            {"record_id": "execution_segments_local-0099", "segment_range": [0, 6]},
            "invalid_segment_record",
        ),
        (
            {"record_id": "execution_segments_local-0099", "segment_range": [True, 1]},
            "invalid_segment_range",
        ),
        (
            {"record_id": "execution_segments_local-0099", "segment_range": [-1, 1]},
            "invalid_segment_range",
        ),
        (
            {"record_id": "stage_earlier", "segment_range": [0, 1]},
            "invalid_segment_range",
        ),
    ],
)
def test_record_selection_cannot_guess_another_event_or_invalid_range(
    pending, query_request, code
):
    set_source(pending, rows(6, start=1000))
    answer = pending.call(dict(kind="record", **query_request))
    assert answer["evidence"]["error"]["code"] == code and answer["data"] is None


def test_future_segment_details_remain_unavailable(pending):
    set_source(pending, rows(1, start=pending.event["step_id"]))
    answer = pending.call(
        dict(kind="record", record_id=segments.record_id(pending.view))
    )
    assert (
        answer["evidence"]["error"]["code"] == "future_or_invalid_record"
        and answer["data"] is None
    )


def test_main_proof_does_not_claim_details_and_prepared_detail_needs_actual_public_output(
    transport,
):
    p = transport
    original = rows(6, start=1900)
    set_source(p, original)
    wire.prepare(p.root, p.event["event_id"], p.view)
    main = json.loads((p.folder / "transport.json").read_text())["complete_packet"]
    p.log.write_text("")
    public_receipt(p, main, p.view["view_images"], call_id="summary-only")
    proof = wire.verify(p.root, p.event["event_id"], p.prepared)
    assert (
        proof["main_details_not_inlined"] == ["input.new_execution_segments"]
        and proof["supplements"] == []
    )
    assert paths.expand(main)["input"]["new_execution_segments"]["details_not_inlined"]
    _, saved, _ = supplement(
        p,
        dict(kind="record", record_id=segments.record_id(p.view), segment_range=[1, 3]),
    )
    assert paths.expand(saved["complete_packet"])["data"]["value"] == original[1:4]
    with pytest.raises(wire.DeliveryIncomplete):
        wire.verify(p.root, p.event["event_id"], p.prepared)
    public_receipt(p, saved["complete_packet"], [], call_id="actual-selected-details")
    proof = wire.verify(p.root, p.event["event_id"], p.prepared)
    assert proof["main_details_not_inlined"] == ["input.new_execution_segments"]
    assert proof["supplements"][0]["call_id"] == "actual-selected-details"
    assert not (p.folder / "staged.json").exists()


def test_actual_generated_helper_delivers_index_and_selected_original_details_once(
    transport, tmp_path
):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for actual generated helper execution")
    p = transport
    original = rows(6, start=1900)
    set_source(p, original)
    wire.prepare(p.root, p.event["event_id"], p.view)
    main = json.loads((p.folder / "transport.json").read_text())
    p.log.write_text("")
    public_receipt(p, main["complete_packet"], p.view["view_images"])
    query = dict(
        kind="record", record_id=segments.record_id(p.view), segment_range=[2, 4]
    )
    _, detail, _ = supplement(p, query)
    pictures = {
        image["path"]: "data:image/png;base64,"
        + base64.b64encode(Path(image["path"]).read_bytes()).decode()
        for image in p.view["view_images"]
    }
    program = (
        r"""
const memory=new Map(),load=k=>memory.get(k),store=(k,v)=>memory.set(k,v),outputs=[],commands=[];
const text=x=>outputs.push({type:'input_text',text:JSON.stringify(x)});
const image=x=>outputs.push({type:'input_image',image_url:x});
const main=MAIN,detail=DETAIL,pictures=PICTURES;
const tools={exec_command:async({cmd})=>{
  commands.push(cmd); const pages=cmd.includes('--action evidence')?detail.packets:main.packets;
  const part=Number(cmd.match(/--page (\d+)/)?.[1]||1);
  return{exit_code:0,output:JSON.stringify(pages[part-1])};
},view_image:async({path})=>{if(!pictures[path])throw Error('wrong exact RGB path');return{image_url:pictures[path]};}};
(async()=>{const helper=SOURCE;await helper();await helper(null,QUERY);
process.stdout.write(JSON.stringify({outputs,commands,state:load('bounded_worker_view')}));})();
""".replace("MAIN", json.dumps(main))
        .replace("DETAIL", json.dumps(detail))
        .replace("PICTURES", json.dumps(pictures))
        .replace("SOURCE", worker_source(p.root, p.worker, p.event["event_id"]))
        .replace("QUERY", json.dumps(query))
    )
    script_path = tmp_path / "actual_segment_helper.js"
    script_path.write_text(program)
    result = json.loads(
        subprocess.run(
            [node, str(script_path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout
    )
    actual_packets = [
        json.loads(item["text"])
        for item in result["outputs"]
        if item["type"] == "input_text"
    ]
    assert len(actual_packets) == 2
    assert wire.equal(actual_packets[0], main["complete_packet"])
    assert wire.equal(actual_packets[1], detail["complete_packet"])
    assert paths.expand(actual_packets[1])["data"]["value"] == original[2:5]
    assert result["state"]["delivered"]
    row = dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        payload=dict(
            type="custom_tool_call_output",
            call_id="actual-generated-index-and-query",
            output=result["outputs"],
        ),
    )
    p.log.write_text(json.dumps(row) + "\n")
    proof = wire.verify(p.root, p.event["event_id"], p.prepared)
    assert proof["main_details_not_inlined"] == ["input.new_execution_segments"]
    assert proof["supplements"][0]["call_id"] == "actual-generated-index-and-query"
    assert (
        not (p.folder / "staged.json").exists()
        and not (p.native / "decision.json").exists()
    )


def test_dedicated_worker_and_coordinator_wait_contracts_use_same_cell_for_300_seconds():
    worker = task("original-helper")
    assert "yield_time_ms:300000 and max_tokens:32000" in worker
    assert "yield_time_ms:300000 and max_tokens:32000" in WORKER_INPUT_POLICY
    assert "same cell" in worker and "resend a decision" in worker
    assert (
        json.loads(script("original-helper").splitlines()[0].split("@exec:", 1)[1])[
            "yield_time_ms"
        ]
        == 60000
    )
    for name in ("COORDINATOR_V2_PROMPT.txt", "COORDINATOR_PARKED_PROMPT.txt"):
        prompt = (PROJECT_ROOT / "config" / name).read_text()
        assert (
            "functions.wait on that same cell with yield_time_ms:300000 and max_tokens:32000"
            in prompt
        )
        assert "without restarting or resending a routing operation" in prompt
    # The fallback actor also avoids minute-by-minute model renewals; its
    # first exec/output budget and native decision protocol stay unchanged.
    single = (PROJECT_ROOT / "config/ACTOR_PROMPT.txt").read_text()
    assert "yield_time_ms300000,max_tokens24000" in single
    assert '"yield_time_ms":60000,"max_output_tokens":24000' in single
    assert "as soon as the real event completes" in single
