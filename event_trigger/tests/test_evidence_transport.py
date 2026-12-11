"""Supplements require actual public delivery and preserve the main ticket."""

from datetime import datetime, timedelta, timezone
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from event_trigger.launcher import bounded_delivery as wire, delegation as d
from event_trigger.launcher.contract_view import compile_contract, digest
from event_trigger.launcher.delegate_helper import worker_source
from event_trigger.launcher.evidence_api import EvidenceBindingError
from event_trigger.launcher.local_channel import atomic
from test_evidence_api import (
    pending,
)  # A separate synthetic episode and the real protected ACK reader.


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def history():
    return dict(kind="history", steps=[1952], camera="cam_left_wrist", arm="left")


def public_receipt(p, visible, images, *, target=None, call_id="supplement-visible"):
    blocks = [dict(type="input_text", text=wire.encoded(visible))]
    blocks += [
        dict(
            type="input_image",
            image_url="data:image/png;base64,"
            + base64.b64encode(Path(item["path"]).read_bytes()).decode(),
        )
        for item in images
    ]
    row = dict(
        timestamp=(datetime.now(timezone.utc) + timedelta(seconds=10)).isoformat(),
        payload=dict(type="custom_tool_call_output", call_id=call_id, output=blocks),
    )
    with (target or p.log).open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    return row


@pytest.fixture
def transport(pending, monkeypatch):
    p = pending
    packet = read(p.event["input_path"])
    packet["system0_proposal"] = dict(
        candidate_id="exact-candidate",
        command_hash="immutable-32-command-hash",
        commands=[[n, False] for n in range(32)],
    )
    atomic(p.event["input_path"], packet)
    p.event["input_sha256"] = sha(p.event["input_path"])
    atomic(p.root / "current_event.json", p.event)
    atomic(p.native / "event.json", p.event)
    assignment = read(p.folder / "assignment.json")
    assignment.update(
        input_sha256=p.event["input_sha256"], coordinator_thread_id="coordinator"
    )
    atomic(p.folder / "assignment.json", assignment)
    contract, types, _ = compile_contract(p.schema)
    images = [dict(item, role="current_rgb") for item in p.rows[-1]["after_images"]]
    p.view = dict(
        event=dict(event_id=p.event["event_id"], index=p.event["index"]),
        input=packet,
        decision_contract=contract,
        types_added=types,
        view_images=images,
    )
    atomic(p.folder / "view.json", p.view)
    p.prepared.update(
        input_sha256=p.event["input_sha256"],
        view_sha256=sha(p.folder / "view.json"),
        prepared_at=(datetime.now(timezone.utc) - timedelta(seconds=2)).isoformat(),
        images=[dict(path=i["path"], sha256=sha(i["path"])) for i in images],
    )
    atomic(p.folder / "prepared.json", p.prepared)
    atomic(
        p.native / "presentation_receipt.json",
        dict(
            native_input_sha256=p.event["input_sha256"],
            native_schema_sha256=digest(p.schema),
        ),
    )
    p.log = p.root / "actual-worker-public.jsonl"
    p.log.write_text("")
    binding = p.root / "delegation/agents" / p.thread / "actor_binding.json"
    atomic(binding, dict(read(binding), session_path=str(p.log)))
    wire.prepare(p.root, p.event["event_id"], p.view)
    p.prepared = read(p.folder / "prepared.json")
    p.main = read(p.folder / "transport.json")
    public_receipt(p, p.main["complete_packet"], images, call_id="main-visible")
    monkeypatch.setattr(d.DelegatedUsage, "refresh", lambda self: {})
    p.decision = dict(
        mode="approve",
        prefix=4,
        assessment=dict(outcome="uncertain", reason="Aligned exact prefix."),
    )
    return p


def supplement(p, request=None):
    first = wire.supplement(
        p.root,
        p.worker,
        p.event["event_id"],
        p.prepared["view_sha256"],
        request or history(),
    )
    identifier = first["delivery"]["supplement_id"]
    saved = p.folder / "supplements" / identifier / "transport.json"
    return first, read(saved), saved


def decide(p):
    return d.decide(
        p.root, p.worker, p.event["event_id"], p.decision, p.prepared["view_sha256"]
    )


def test_preparation_alone_cannot_stage_but_exact_public_text_and_image_can(transport):
    p = transport
    old = (p.folder / "prepared.json").read_bytes()
    first, saved, _ = supplement(p)
    assert first["delivery"]["view_sha256"] == p.prepared["view_sha256"]
    assert saved["images"] and not (p.folder / "staged.json").exists()
    result = decide(p)
    assert result["needs_evidence_recovery"] and result.get("decision_path") is None
    assert not (p.folder / "decision_attempt.json").exists()
    assert not (p.folder / "control_contract_failure.json").exists()
    assert not (p.root / "delegation_failure.json").exists()
    assert (p.folder / "prepared.json").read_bytes() == old
    images = saved["complete_packet"]["view_images"]
    public_receipt(p, saved["complete_packet"], images)
    proof = wire.verify(p.root, p.event["event_id"], p.prepared)
    assert len(proof["supplements"]) == 1
    assert proof["supplements"][0]["call_id"] == "supplement-visible"
    result = decide(p)
    staged = read(result["decision_path"])
    assert staged["view_sha256"] == p.prepared["view_sha256"]
    assert staged["input_sha256"] == p.event["input_sha256"]
    assert staged["decision"] == p.decision
    assert not Path(
        p.event["decision_path"]
    ).exists()  # No native relay or physical action.
    assert (
        read(p.event["input_path"])["system0_proposal"]
        == p.view["input"]["system0_proposal"]
    )


def test_complete_wait_return_proves_main_text_and_images_without_refresh(transport):
    p = transport
    row = read_public = json.loads(p.log.read_text().splitlines()[0])
    row["payload"]["type"] = "function_call_output"
    row["payload"]["call_id"] = "wait-returned-complete-view"
    interim = dict(
        timestamp=row["timestamp"],
        payload=dict(
            type="custom_tool_call_output",
            call_id="initial-long-exec",
            output="Script running with cell ID 3\nOutput:\n",
        ),
    )
    p.log.write_text(json.dumps(interim) + "\n" + json.dumps(row) + "\n")
    proof = wire.verify(p.root, p.event["event_id"], p.prepared)
    assert all(
        page["call_id"] == "wait-returned-complete-view" for page in proof["pages"]
    )
    accepted = decide(p)
    assert accepted["decision_path"] and not accepted.get("needs_evidence_recovery")
    assert not (p.folder / "delivery_incomplete.json").exists()


def test_wait_supplement_requires_its_actual_complete_images(transport):
    p = transport
    _, saved, _ = supplement(p)
    row = public_receipt(
        p, saved["complete_packet"], saved["complete_packet"]["view_images"]
    )
    lines = p.log.read_text().splitlines()
    row["payload"]["type"] = "function_call_output"
    row["payload"]["call_id"] = "wait-returned-supplement"
    p.log.write_text("\n".join(lines[:-1] + [json.dumps(row)]) + "\n")
    proof = wire.verify(p.root, p.event["event_id"], p.prepared)
    assert proof["supplements"][0]["call_id"] == "wait-returned-supplement"
    row["payload"]["output"].pop()  # A wait label does not waive actual RGB delivery.
    p.log.write_text("\n".join(lines[:-1] + [json.dumps(row)]) + "\n")
    with pytest.raises(wire.DeliveryIncomplete):
        wire.verify(p.root, p.event["event_id"], p.prepared)


@pytest.mark.parametrize(
    "damage",
    ["text", "missing_image", "wrong_image", "other_recipient", "separate_pages"],
)
def test_only_actual_exact_complete_supplement_is_accepted(transport, damage):
    p = transport
    _, saved, _ = supplement(p)
    complete = saved["complete_packet"]
    images = complete["view_images"]
    if damage == "text":
        complete["data"]["through_ack"] += 1
        public_receipt(p, complete, images)
    elif damage == "missing_image":
        public_receipt(p, complete, [])
    elif damage == "wrong_image":
        public_receipt(p, complete, p.view["view_images"][:1])
    elif damage == "other_recipient":
        public_receipt(p, complete, images, target=p.root / "another-thread.jsonl")
    else:
        for part in saved["packets"]:
            public_receipt(p, part, part.get("view_images", []))
    with pytest.raises(ValueError):
        wire.verify(p.root, p.event["event_id"], p.prepared)
    assert not (p.folder / "staged.json").exists()
    assert not Path(p.event["decision_path"]).exists()


@pytest.mark.parametrize(
    "query_request,status,has_image",
    [
        (history(), "ok", True),
        (dict(kind="history", steps=[1959], camera="cam_left_wrist"), "reuse", False),
        (dict(kind="history", steps=[1960], camera="cam_high"), "error", False),
    ],
)
def test_success_none_reuse_and_query_error_all_require_public_delivery(
    transport, query_request, status, has_image
):
    p = transport
    _, saved, _ = supplement(p, query_request)
    complete = saved["complete_packet"]
    assert complete["evidence"]["status"] == status
    assert bool(complete["view_images"]) is has_image
    if status == "reuse":
        assert complete["data"]["selections"][0]["reader"]["image_path"] is None
    elif status == "error":
        assert complete["evidence"]["error"]["code"] == "future_ack"
        assert complete["data"] is None and "error" not in complete
    with pytest.raises(wire.DeliveryIncomplete):
        wire.verify(p.root, p.event["event_id"], p.prepared)
    public_receipt(p, complete, complete["view_images"])
    assert wire.verify(p.root, p.event["event_id"], p.prepared)["supplements"]
    assert not (p.folder / "staged.json").exists()


def test_missing_reader_output_file_is_recoverable_text_only_supplement(
    transport, monkeypatch
):
    from event_trigger.launcher import evidence_api

    p = transport
    missing = (
        p.root / "delegation/workers" / p.worker / "evidence/context_0_0/missing.png"
    )

    def absent(*args, **kwargs):
        return type(
            "Process",
            (),
            dict(
                returncode=0,
                stdout=json.dumps([dict(image_path=str(missing))]),
                stderr="",
            ),
        )()

    monkeypatch.setattr(evidence_api.subprocess, "run", absent)
    _, saved, _ = supplement(p)
    complete = saved["complete_packet"]
    assert complete["evidence"]["error"]["code"] == "reader_image_missing"
    assert complete["view_images"] == []
    public_receipt(p, complete, [])
    assert wire.verify(p.root, p.event["event_id"], p.prepared)["supplements"]
    assert not (p.root / "delegation_failure.json").exists()


def test_batch_duplicate_selection_reuses_one_actual_image(transport):
    p = transport
    selection = dict(steps=[1952], camera="cam_left_wrist")
    _, saved, _ = supplement(p, dict(kind="history", queries=[selection, selection]))
    complete = saved["complete_packet"]
    assert len(complete["view_images"]) == 1
    assert complete["data"]["selections"][1]["reader"] == dict(reuse_batch_result=0)
    public_receipt(p, complete, complete["view_images"])
    assert wire.verify(p.root, p.event["event_id"], p.prepared)["supplements"]


@pytest.mark.parametrize(
    "damage",
    [
        "thread",
        "current",
        "input",
        "schema",
        "view",
        "staged",
        "retired",
        "cancelled",
        "compaction",
    ],
)
def test_cached_supplement_still_validates_actual_current_ticket(
    transport, monkeypatch, damage
):
    p = transport
    _, saved, target = supplement(p)
    original = target.read_bytes()
    if damage == "thread":
        monkeypatch.setenv("CODEX_THREAD_ID", "different-worker")
    elif damage == "current":
        atomic(p.root / "current_event.json", dict(p.event, step_id=1960))
    elif damage == "input":
        atomic(p.event["input_path"], dict(other_candidate=True))
    elif damage == "schema":
        atomic(p.event["schema_path"], {})
    elif damage == "view":
        atomic(p.folder / "view.json", {})
    elif damage == "staged":
        atomic(p.folder / "staged.json", {})
    elif damage == "retired":
        atomic(p.native / "retired.json", {})
    elif damage == "cancelled":
        atomic(p.root / "operator_cancelled.json", {})
    else:
        atomic(
            p.root / "delegation/agents" / p.thread / "controller_token_usage.json",
            dict(context_compaction_generation=1),
        )
    expected = (
        wire.DeliveryIncomplete if damage == "compaction" else EvidenceBindingError
    )
    with pytest.raises(expected):
        supplement(p)
    assert target.read_bytes() == original


def test_cached_query_does_not_reread_native_manifest_or_rewrite_main_view(
    transport, monkeypatch
):
    from event_trigger.launcher import evidence_api

    p = transport
    first, _, target = supplement(p)
    before = {
        path: path.read_bytes()
        for path in [
            target,
            p.folder / "prepared.json",
            p.folder / "view.json",
            p.native / "input.json",
            p.native / "schema.json",
        ]
    }
    monkeypatch.setattr(
        evidence_api,
        "query",
        lambda *a, **k: pytest.fail("Cached immutable query must not rerun reader"),
    )
    again = wire.supplement(
        p.root,
        p.worker,
        p.event["event_id"],
        p.prepared["view_sha256"],
        dict(arm="left", camera="cam_left_wrist", steps=[1952], kind="history"),
    )
    assert again == first
    assert {path: path.read_bytes() for path in before} == before


def run_worker_js(p, tmp_path, supplement_packets, *, recovery=None):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to execute the generated helper")
    payload = dict(
        source=worker_source(
            p.root, p.worker, p.event["event_id"], recovery_token=recovery
        ),
        main=p.main["packets"],
        supplement=supplement_packets,
        query=history(),
        decision=p.decision,
        recovery=recovery,
        event=p.event["event_id"],
    )
    runner = tmp_path / "generated-worker.cjs"
    runner.write_text(r"""
const fs=require('fs');
const p=JSON.parse(fs.readFileSync(0,'utf8'));
const clone=x=>JSON.parse(JSON.stringify(x));
const memory={};
if(p.recovery) memory.bounded_worker_view={event_id:'retired-event',view_sha256:'retired-hash',submission_uncertain:true};
const commands=[],texts=[],images=[],views=[],stores=[];
const load=key=>memory[key];
const store=(key,value)=>{memory[key]=value;stores.push([key,clone(value)]);};
const text=value=>texts.push(clone(value));
const image=(value,detail)=>images.push({value,detail});
const tools={
  exec_command:async options=>{
    commands.push(options);
    const action=options.cmd.match(/--action (\S+)/)[1];
    const n=Number((options.cmd.match(/--page (\d+)/)||[])[1]||1);
    let value;
    if(action==='view'||action==='recover-view') value=p.main[0];
    else if(action==='page') value=p.main[n-1];
    else if(action==='evidence') value=p.supplement[0];
    else if(action==='evidence-page') value=p.supplement[n-1];
    else if(action==='decide') value={event_id:p.event,decision_path:'actual-staged.json'};
    else if(action==='await-next') value={window_done:true,finished:false};
    else throw Error('Unexpected command '+action);
    return {exit_code:0,output:JSON.stringify(value)};
  },
  write_stdin:async()=>{throw Error('No polling expected for ready local pages');},
  view_image:async options=>{
    views.push(options);
    return {image_url:'data:image/png;base64,'+fs.readFileSync(options.path).toString('base64')};
  }
};
(async()=>{
  const helper=eval('('+p.source+')');
  await helper();
  const before=clone(memory),storesBefore=stores.length;
  await helper(null,p.query);
  const after=clone(memory),storesAfter=stores.length;
  await helper(p.decision);
  process.stdout.write(JSON.stringify({commands,texts,images,views,stores,before,after,storesBefore,storesAfter,memory}));
})().catch(error=>{process.stderr.write(error.stack);process.exitCode=1;});
""")
    result = subprocess.run(
        [node, str(runner)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_generated_helper_batches_all_evidence_pages_images_without_changing_main_binding(
    transport, tmp_path
):
    p = transport
    first, saved, _ = supplement(p)
    # Keep the real image and original response shape, with a long Unicode field
    # that exercises actual generated JS string/page reassembly in one helper.
    complete = saved["complete_packet"]
    body = {
        key: value
        for key, value in complete.items()
        if key not in ("delivery", "view_images")
    }
    body["data"]["reader_test_note"] = "Exact bounded UTF8 evidence.证据🙂\n" * 700
    packets = wire.pages(
        body, p.event["event_id"], p.prepared["view_sha256"], complete["view_images"]
    )
    for part in packets:
        part["delivery"]["supplement_id"] = first["delivery"]["supplement_id"]
    assert len(packets) > 1
    result = run_worker_js(p, tmp_path, packets)
    assert result["before"] == result["after"]
    assert result["storesBefore"] == result["storesAfter"] == 1
    assert (
        result["before"]["bounded_worker_view"]["view_sha256"]
        == p.prepared["view_sha256"]
    )
    visible = result["texts"][1]
    assert visible["data"]["reader_test_note"] == body["data"]["reader_test_note"]
    assert visible["delivery"]["complete"] and visible["delivery"]["ready"]
    assert visible["view_images"] == complete["view_images"]
    commands = [item["cmd"] for item in result["commands"]]
    actions = [cmd.split("--action ")[1].split()[0] for cmd in commands]
    assert (
        actions.count("evidence") == 1
        and actions.count("evidence-page") == len(packets) - 1
    )
    assert actions.count("decide") == 1 and actions[-1] == "await-next"
    decision_command = next(cmd for cmd in commands if " --action decide " in cmd)
    assert (
        p.prepared["view_sha256"] in decision_command
        and p.event["event_id"] in decision_command
    )
    assert len(result["views"]) == len(p.view["view_images"]) + len(
        complete["view_images"]
    )
    assert all(item["detail"] == "original" for item in result["views"])
    assert all(item["detail"] == "original" for item in result["images"])
    assert not any(
        action in actions for action in ("schema", "current", "helper", "index")
    )


def test_recovery_generated_helper_starts_recover_view_with_fresh_store_key(
    transport, tmp_path
):
    p = transport
    _, saved, _ = supplement(p)
    token = "0123456789abcdef0123456789abcdef"
    result = run_worker_js(p, tmp_path, saved["packets"], recovery=token)
    assert "--action recover-view" in result["commands"][0]["cmd"]
    assert (
        "--recovery-token " in result["commands"][0]["cmd"]
        and token in result["commands"][0]["cmd"]
    )
    key = "bounded_worker_view:" + token
    assert key in result["before"] and result["before"][key]["delivered"]
    assert result["before"]["bounded_worker_view"]["view_sha256"] == "retired-hash"
    assert result["after"] == result["before"]
    assert result["memory"]["bounded_worker_view"]["submission_uncertain"] is True
    assert result["memory"][key]["window_done"] is True
    assert result["memory"][key]["delivered"] is False
