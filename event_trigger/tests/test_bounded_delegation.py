import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from event_trigger.launcher import bounded_delivery as w, delegation as d
from event_trigger.launcher.delegate_helper import worker_source, coordinator_source
from event_trigger.launcher.local_channel import atomic


def assemble(packets):
    root, strings = {}, {}

    def put(path, value):
        nonlocal root
        if not path:
            root = value
            return
        obj = root
        for i, key in enumerate(path):
            last = i == len(path) - 1
            if isinstance(obj, list):
                while len(obj) <= key:
                    obj.append(None)
            if last:
                obj[key] = value
            else:
                if (obj.get(key) if isinstance(obj, dict) else obj[key]) is None:
                    obj[key] = [] if isinstance(path[i + 1], int) else {}
                obj = obj[key]

    for packet in packets:
        for item in packet["values"]:
            if "value" in item:
                put(item["path"], item["value"])
            else:
                strings.setdefault(tuple(item["path"]), {})[item["offset"]] = item[
                    "string_json"
                ]
    for path, parts in strings.items():
        put(path, json.loads("".join(parts[i] for i in sorted(parts))))
    return root


def test_complete_utf8_view_has_bounded_pages_and_no_loss_or_schema_invention():
    value = dict(
        event=dict(event_id="local-0000"),
        decision_contract={"mode": ["eef", "approve"]},
        input=dict(
            rows=[[0.0, True, i] for i in range(300)],
            empty=[],
            nested=dict(text="证据🙂\\\n" * 4000),
        ),
        standing_context=dict(rules="Actual complete rules. " * 500),
    )
    packets = w.pages(value, "local-0000", "view", [])
    assert len(packets) > 1
    assert all(len(w.encoded(p)) <= w.PAGE_CHARS for p in packets)
    assert (
        sum(p["delivery"]["ready"] for p in packets) == 1
        and packets[-1]["delivery"]["ready"]
    )
    assert assemble(packets) == value
    with pytest.raises(ValueError, match="Complete delivery exceeds"):
        w.pages(dict(huge="x" * 100000), "local-0000", "view", [])


def test_internal_escaping_overhead_does_not_reject_a_complete_deliverable_view(
    tmp_path,
):
    value = dict(input=dict(recent_history='"\\\n' * 9000))
    packets = w.pages(value, "local-0000", "exact-view", [])
    assert sum(len(w.encoded(p)) for p in packets) > w.MAX_TEXT_CHARS
    complete = dict(
        value, delivery=dict(packets[-1]["delivery"], complete=True), view_images=[]
    )
    assert len(w.encoded(complete)) < w.MAX_TEXT_CHARS
    assert assemble(packets) == value
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required to verify actual generated helper")
    program = r"""
const memory=new Map(),load=k=>memory.get(k),store=(k,v)=>memory.set(k,v);
const emitted=[],text=v=>emitted.push(v),image=()=>{};
const packets=PACKETS;
const tools={exec_command:async({cmd})=>{const n=cmd.match(/--page (\d+)/);
 return {exit_code:0,output:JSON.stringify(packets[n?Number(n[1])-1:0])};},view_image:async()=>{throw Error('No images');}};
const helper=SOURCE; (async()=>{await helper();console.log(JSON.stringify({emitted,state:load('bounded_worker_view')}));})();
""".replace("PACKETS", json.dumps(packets)).replace(
        "SOURCE", worker_source(tmp_path, "worker-0000", "local-0000")
    )
    path = tmp_path / "transport_regression.js"
    path.write_text(program)
    run = subprocess.run(
        [node, str(path)], capture_output=True, text=True, check=True, timeout=15
    )
    result = json.loads(run.stdout)
    assert result["emitted"] == [complete] and result["state"]["delivered"]


def test_real_capacity_fault_reports_exact_view_and_counts(tmp_path):
    event = "local-0000"
    folder = tmp_path / "delegation/events" / event
    atomic(folder / "prepared.json", dict(view_sha256="same-view"))
    view = dict(
        event=dict(event_id=event, index=0),
        input=dict(text="字" * 35000),
        decision_contract={},
        view_images=[],
    )
    with pytest.raises(w.DeliveryCapacityExceeded) as error:
        w.prepare(tmp_path, event, view)
    marker = json.loads((folder / "delivery_capacity_failure.json").read_text())
    assert marker == error.value.receipt
    assert marker["text_chars"] < 80000 and marker["text_bytes"] > 100000
    assert marker["view_sha256"] == "same-view" and not marker["physical_dispatch"]
    assert not (folder / "transport.json").exists()
    from event_trigger.launcher.evidence_recovery import classify

    result = classify(tmp_path, dict(event_id=event), dict(view_sha256="same-view"))
    assert result["kind"] == "blocked" and result["capacity"] == marker


def test_stable_evidence_api_is_delivered_once_with_the_proved_presentation():
    base = dict(
        event=dict(event_id="local-0000", index=0), input={}, decision_contract={}
    )
    assert "evidence_api" in w.visible(
        dict(base, presentation_guide="First recipient/context")
    )
    assert "evidence_api" not in w.visible(base)


def test_many_stage_corrections_remain_bounded_and_are_incremental(tmp_path):
    atomic(
        tmp_path / "config.json",
        dict(
            agent=dict(
                decision_mode="delegated_v2",
                delegation=dict(worker_lifetime="bounded_window"),
            )
        ),
    )
    notes = tmp_path / "episode/agent/NOTES.md"
    notes.parent.mkdir(parents=True)
    rows = []
    for i in range(300):
        row = dict(
            stage=dict(instance_id="stage"),
            decision=dict(
                mode="eef",
                reason="Public judgment. " * 100,
                assessment=dict(
                    current_subgoal="A measured correction", execution_status="failed"
                ),
            ),
            acknowledged_operation=dict(start_step=i, end_step=i + 1, executed_steps=1),
        )
        rows.append(
            f"<!-- accepted-decision:local-{i:04d} -->\n```json\n"
            + json.dumps(row)
            + "\n```\n"
        )
    notes.write_text("".join(rows))
    atomic(tmp_path / "delegation/active_worker.json", {})
    first = d.acknowledged_memory(
        tmp_path, dict(step_id=300, system05=dict(instance_id="stage"))
    )
    assert len(first["entries"]) == 2 and len(first["correction_index"]) == 8
    assert first["older_records_available"] and len(w.encoded(first)) < 10000
    assert json.loads((Path(first["directory"]) / "local-0000.json").read_text())[
        "decision"
    ]["reason"].startswith("Public judgment")
    atomic(tmp_path / "delegation/active_worker.json", dict(memory_through=300))
    delta = d.acknowledged_memory(
        tmp_path, dict(step_id=300, system05=dict(instance_id="stage"))
    )
    assert delta["entries"] == [] and delta["correction_index"] == []


def delivery_fixture(root):
    folder = root / "delegation/events/local-0000"
    folder.mkdir(parents=True)
    images = [b"actual png camera " + str(i).encode() for i in range(3)]
    metadata = [dict(path="camera" + str(i)) for i in range(3)]
    packets = w.pages(
        dict(
            decision_contract={"fields": 8}, input={"number": 0.0, "long": "x" * 30000}
        ),
        "local-0000",
        "hash",
        metadata,
    )
    prepared = dict(
        thread_id="worker",
        prepared_at="2026-10-24T00:00:00Z",
        view_sha256="hash",
        images=[dict(sha256=hashlib.sha256(i).hexdigest()) for i in images],
    )
    log = root / "session.jsonl"
    atomic(
        root / "delegation/agents/worker/actor_binding.json",
        dict(session_path=str(log)),
    )
    atomic(
        folder / "transport.json",
        dict(packets=packets, page_hashes=[w.digest(p) for p in packets]),
    )
    blocks = [dict(type="input_text", text=w.encoded(p)) for p in packets]
    blocks += [
        dict(
            type="input_image",
            image_url="data:image/png;base64," + base64.b64encode(i).decode(),
        )
        for i in images
    ]
    row = dict(
        timestamp="2026-10-24T00:00:01Z",
        payload=dict(
            type="custom_tool_call_output", call_id="actual-tool", output=blocks
        ),
    )
    log.write_text(json.dumps(row) + "\n")
    return prepared, log, row


@pytest.mark.parametrize(
    "mutation",
    [
        "none",
        "missing_page",
        "changed_page",
        "missing_image",
        "wrong_image",
        "only_files",
        "js_number",
    ],
)
def test_ready_requires_actual_complete_public_text_and_images(tmp_path, mutation):
    prepared, log, row = delivery_fixture(tmp_path)
    blocks = row["payload"]["output"]
    if mutation == "missing_page":
        blocks.pop(0)
    elif mutation == "changed_page":
        blocks[0]["text"] = blocks[0]["text"].replace('"fields":8', '"fields":7')
    elif mutation == "missing_image":
        blocks.pop()
    elif mutation == "wrong_image":
        blocks[-1]["image_url"] = "data:image/png;base64,eA=="
    elif mutation == "only_files":
        blocks.clear()
    elif mutation == "js_number":
        for b in blocks:
            if b["type"] == "input_text":
                b["text"] = b["text"].replace("0.0", "0")
    log.write_text(json.dumps(row) + "\n")
    if mutation in ("none", "js_number"):
        receipt = w.verify(tmp_path, "local-0000", prepared)
        assert json.loads(json.dumps(receipt)) == receipt and receipt["pages"]
    else:
        with pytest.raises(ValueError):
            w.verify(tmp_path, "local-0000", prepared)
    assert not list(tmp_path.glob("**/staged.json"))


def test_real_generated_helper_reads_all_pages_in_one_invocation_per_judgment(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for generated helper execution")
    program = r"""
const memory=new Map(),load=k=>memory.get(k),store=(k,v)=>memory.set(k,v);
const emitted=[],commands=[];let staged=0;
const text=v=>emitted.push(v),image=v=>emitted.push({image:v});
const page=(event,part)=>({delivery:{event_id:event,view_sha256:event,part,parts:2,ready:part===2},
 values:[{path:['input'],value:{current:event}}],...(part===2?{view_images:[{path:'main'},{path:'left'},{path:'right'}]}:{})});
const tools={exec_command:async({cmd})=>{commands.push(cmd);let value;
 if(cmd.includes('--action decide')){staged++;value={decision_path:'staged'+staged};}
 else if(cmd.includes('--action await-next'))value=staged===1?{next_event_id:'local-0001'}:{window_done:true};
 else value=page(cmd.includes('local-0001')?'local-0001':'local-0000',cmd.includes('--action page')?2:1);
 return{exit_code:0,output:JSON.stringify(value)};},view_image:async({path})=>({image_url:path})};
const helper=SOURCE;(async()=>{await helper();await helper({mode:'approve',steps:4});await helper({mode:'approve',steps:4});
console.log(JSON.stringify({emitted,commands,state:load('bounded_worker_view')}));})();
""".replace("SOURCE", worker_source(tmp_path, "worker-0000", "local-0000"))
    run = subprocess.run(
        [node, "-e", program], capture_output=True, text=True, check=True, timeout=15
    )
    result = json.loads(run.stdout)
    assert len([x for x in result["emitted"] if "delivery" in x]) == 2
    assert all(x["delivery"]["complete"] for x in result["emitted"] if "delivery" in x)
    assert len([x for x in result["emitted"] if "image" in x]) == 6
    assert sum("--action decide" in x for x in result["commands"]) == 2
    assert result["state"]["window_done"]
    # Three model/tool invocations total: bootstrap then two complete decisions.
    assert "functions.wait" not in coordinator_source(tmp_path)


@pytest.mark.parametrize(
    "failed_action,missing_receipt,expected_retry",
    [
        ("view", False, True),
        ("await-next", False, True),
        ("decide", False, False),
        ("view", True, False),
    ],
)
def test_generated_helper_only_retries_confirmed_terminated_read(
    failed_action, missing_receipt, expected_retry, tmp_path
):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for generated helper execution")
    program = (
        r"""
const mem=new Map(),load=k=>mem.get(k),store=(k,v)=>mem.set(k,v),text=()=>{},image=()=>{};
const calls={};let failed=false;
const tools={exec_command:async({cmd})=>{
 const action=cmd.match(/--action ([a-z-]+)/)[1];calls[action]=(calls[action]||0)+1;
 if(action===FAIL&&!failed){failed=true;return MISSING?{output:''}:{exit_code:143,output:'terminated'};}
 const value=action==='decide'?{decision_path:'staged'}:action==='await-next'?{window_done:true}:
 {delivery:{event_id:'local-0000',view_sha256:'exact',part:1,parts:1,ready:true},values:[],view_images:[]};
 return{exit_code:0,output:JSON.stringify(value)};
}};
(async()=>{let error=null;try{const helper=SOURCE;await helper();await helper({mode:'approve',steps:4});}catch(e){error=e.message;}
process.stdout.write(JSON.stringify({calls,error}));})();
""".replace("SOURCE", worker_source(tmp_path, "worker-0000", "local-0000"))
        .replace("FAIL", json.dumps(failed_action))
        .replace("MISSING", json.dumps(missing_receipt))
    )
    result = json.loads(
        subprocess.run(
            [node, "-e", program],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    )
    assert result["calls"][failed_action] == (2 if expected_retry else 1)
    assert bool(result["error"]) is not expected_retry
    assert result["calls"].get("decide", 0) <= 1


def test_dead_pump_has_native_failure_signal_without_model_poll(tmp_path, monkeypatch):
    atomic(
        tmp_path / "delegation/workers/worker-0000/pump_process.json",
        dict(pid=99999999, start_ticks="0"),
    )
    from event_trigger.launcher.delegated_usage import DelegatedUsage

    DelegatedUsage(tmp_path).refresh()
    assert (tmp_path / "delegation_failure.json").exists()
    assert (tmp_path / "delegation/workers/worker-0000/pump_failure.json").exists()


@pytest.mark.parametrize(
    "operation,missing_receipt,retries",
    [
        ("resume", False, True),
        ("next", False, True),
        ("resume", True, False),
        ("finish", False, False),
    ],
)
def test_coordinator_transport_retry_preserves_one_metadata_request(
    tmp_path, operation, missing_receipt, retries
):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for generated helper execution")
    program = (
        r"""
const commands=[],emitted=[];let failed=false;
const text=value=>emitted.push(value);
const tools={exec_command:async({cmd})=>{
 commands.push(cmd);
 if(!failed){failed=true;return MISSING?{output:''}:{exit_code:143,output:'terminated'};}
 return{exit_code:0,output:JSON.stringify({worker_id:'worker-0002',event_id:'local-0014'})};
}};
(async()=>{let error=null;try{await (SOURCE)(OP);}catch(e){error=e.message;}
process.stdout.write(JSON.stringify({commands,emitted,error}));})();
""".replace("SOURCE", coordinator_source(tmp_path))
        .replace("OP", json.dumps(operation))
        .replace("MISSING", json.dumps(missing_receipt))
    )
    result = json.loads(
        subprocess.run(
            [node, "-e", program],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    )
    assert len(result["commands"]) == (2 if retries else 1)
    if retries:
        assert result["commands"][0] == result["commands"][1]
        assert "--metadata-request " in result["commands"][0]
        assert result["emitted"] == [
            dict(worker_id="worker-0002", event_id="local-0014")
        ]
        assert result["error"] is None
    else:
        assert result["error"] and result["emitted"] == []
    assert all(
        "--action decide" not in cmd and "--action run-router" not in cmd
        for cmd in result["commands"]
    )


def test_background_error_publishes_result_and_fails_closed(tmp_path, monkeypatch):
    directory = tmp_path / "delegation/workers/worker-0000"
    directory.mkdir(parents=True)

    def broken(*args):
        raise RuntimeError("Synthetic owner failure")

    monkeypatch.setattr(d, "pump", broken)
    d.run_pump(tmp_path, "worker-0000", "local-0000")
    assert (
        json.loads((directory / "pump_result.json").read_text())["error"][
            "replay_allowed"
        ]
        is False
    )
    assert (tmp_path / "delegation_failure.json").exists()
    assert not list(tmp_path.glob("**/decision.json"))


def test_reused_pid_with_different_start_time_is_not_the_owning_pump():
    import os

    fields = (
        (Path("/proc") / str(os.getpid()) / "stat")
        .read_text()
        .rsplit(")", 1)[1]
        .split()
    )
    assert d.process_alive(dict(pid=os.getpid(), start_ticks=fields[19]))
    assert not d.process_alive(dict(pid=os.getpid(), start_ticks="wrong-incarnation"))
