import json
from pathlib import Path
import shlex
import shutil
import subprocess
import os
import re

import pytest

from event_trigger.launcher.actor_helper import source


def test_adapter_command_imports_without_parent_pythonpath(tmp_path):
    encoded = re.search(r"  let cmd = (.*);", source(tmp_path)).group(1)
    command = json.loads(encoded) + " --help"
    env = dict(os.environ, PYTHONPATH="")
    result = subprocess.run(
        command,
        shell=True,
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "--decision-json" in result.stdout


def execute_adapter(
    tmp_path,
    *,
    fail=False,
    schemas=None,
    rounds=1,
    image_failure=False,
    fetch_without_ack=False,
):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to execute the code-mode adapter")
    decision = dict(
        mode="approve", reason="literal '\" $HOME `id` $(id)\nnext", steps=2
    )
    program = """const state = new Map();
const load = k => state.get(k), store = (k,v) => state.set(k,v);
let command, views = 0, calls = 0; const emitted = [];
const text = v => emitted.push(v), image = (v, detail) => emitted.push({image:v, detail});
const tools = {
 exec_command: async args => {calls++; command = args.cmd; return {session_id:17, output:""};},
 write_stdin: async args => ({exit_code: TRANSPORT_ERROR ? 1 : 0, output: TRANSPORT_ERROR ? "uncertain" : JSON.stringify({
   event:{event_id:"local-"+String(calls+1).padStart(4,"0"), images:[{path:"duplicate"}], schema_path:"transport-only"}, input:{current_state:[1]}, decision_contracts:[],
   decision_schema: SCHEMAS ? SCHEMAS[calls-1] : null, context_generation:0,
   view_images:[{path:"left"},{path:"right"}]})}),
 view_image: async ({path}) => { views++; if (IMAGE_FAILURE && path === "right") throw new Error("image failed"); return {image_url:path}; }
};
store("hybrid_actor_event", {run:RUN, event_id:"local-0001", delivered:true});
const step = SOURCE;
(async () => {
 let firstError = null, secondError = null;
 try {for (let n=0;n<ROUNDS;n++) await step(FETCH_WITHOUT_ACK && n ? null : DECISION);} catch(e) {firstError = e.message;}
 if (TRANSPORT_ERROR) {try {await step(DECISION);} catch(e) {secondError = e.message;}}
 console.log(JSON.stringify({command,views,emitted,state:load("hybrid_actor_event"),registry:load("hybrid_actor_schema"),firstError,secondError}));
})();""".replace("TRANSPORT_ERROR", json.dumps(fail)).replace(
        "RUN", json.dumps(str(tmp_path))
    )
    program = (
        program.replace("SCHEMAS", json.dumps(schemas))
        .replace("IMAGE_FAILURE", json.dumps(image_failure))
        .replace("ROUNDS", str(rounds))
    )
    program = program.replace("FETCH_WITHOUT_ACK", json.dumps(fetch_without_ack))
    program = program.replace("SOURCE", source(tmp_path)).replace(
        "DECISION", json.dumps(decision)
    )
    result = subprocess.run(
        [node, "-e", program], check=True, capture_output=True, text=True
    )
    return json.loads(result.stdout), decision


def test_adapter_shell_quotes_decision_and_delivers_one_complete_batch(tmp_path):
    result, decision = execute_adapter(tmp_path)
    argv = shlex.split(result["command"])
    assert json.loads(argv[argv.index("--decision-json") + 1]) == decision
    assert argv[argv.index("--event") + 1] == "local-0001"
    assert result["views"] == 2
    assert [v["detail"] for v in result["emitted"] if "image" in v] == [
        "original",
        "original",
    ]
    assert len(result["emitted"]) == 3
    assert result["state"]["event_id"] == "local-0002"
    assert result["state"]["delivered"]
    assert result["firstError"] is None
    assert "images" not in result["emitted"][0]["event"]
    assert "schema_path" not in result["emitted"][0]["event"]


def test_uncertain_submission_cannot_be_replayed_by_helper(tmp_path):
    result, _ = execute_adapter(tmp_path, fail=True)
    error = json.loads(result["firstError"])
    assert error["kind"] == "nonzero_exit"
    assert error["phase"] == "submit_and_wait"
    assert error["operation"] == "write_stdin"
    assert error["exit_code"] == 1
    assert error["session_id"] == 17
    assert error["output_present"]
    assert error["public_output_tail"] == "uncertain"
    assert not error["replay_allowed"]
    assert "No successfully delivered current event" in result["secondError"]
    assert not result["state"]["delivered"]
    assert result["views"] == 0


def test_schema_registry_delivers_all_recursive_definitions_once(tmp_path):
    first = {
        "type": "object",
        "properties": {"decision": {"$ref": "#/$defs/choice"}},
        "$defs": {
            "choice": {
                "type": "object",
                "properties": {"assessment": {"$ref": "#/$defs/assessment"}},
            },
            "assessment": {"type": "string"},
        },
    }
    next_schema = {
        "type": "object",
        "properties": {"decision": {"$ref": "#/$defs/choice2"}},
        "$defs": {
            "choice2": {
                "type": "object",
                "properties": {"assessment": {"$ref": "#/$defs/assessment"}},
            },
            "assessment": {"type": "string"},
        },
    }
    result, _ = execute_adapter(tmp_path, schemas=[first, first, next_schema], rounds=3)
    packets = [v for v in result["emitted"] if "event" in v]
    assert [len(v["decision_schema"]["definitions_added"]) for v in packets] == [
        2,
        0,
        1,
    ]
    assert (
        packets[1]["decision_schema"]["root_ref"]
        == packets[0]["event"]["event_id"] + "#/decision_schema/root"
    )
    assert "root" not in packets[1]["decision_schema"]
    assert (
        "root" in packets[2]["decision_schema"]
        or packets[2]["decision_schema"]["root_updates"]
    )
    assert all("decision_contracts" not in v for v in packets)
    registry = {}

    def check_refs(value):
        if isinstance(value, dict):
            if "$ref" in value:
                assert value["$ref"].split("/")[-1] in registry
            for item in value.values():
                check_refs(item)
        elif isinstance(value, list):
            for item in value:
                check_refs(item)

    for packet in packets:
        schema = packet["decision_schema"]
        registry.update(schema["definitions_added"])
        check_refs(schema)
    assert result["firstError"] is None


def test_dynamic_schema_bounds_are_losslessly_delivered_without_repeated_root(tmp_path):
    from copy import deepcopy

    first = dict(
        type="object",
        properties=dict(
            decision=dict(
                type="object",
                properties={
                    "steps": dict(type="integer", minimum=1, maximum=32),
                    "reason": dict(
                        type="string", description="Shared instruction. " * 100
                    ),
                },
            )
        ),
    )
    changed = deepcopy(first)
    changed["properties"]["decision"]["properties"]["steps"]["maximum"] = 5
    changed["properties"]["decision"]["properties"]["new_field"] = dict(type="boolean")
    result, _ = execute_adapter(tmp_path, schemas=[first, changed, changed], rounds=3)
    packets = [v["decision_schema"] for v in result["emitted"] if "event" in v]
    reconstructed = deepcopy(packets[0]["root"])
    for operation in packets[1]["root_updates"]:
        keys = [
            k.replace("~1", "/").replace("~0", "~")
            for k in operation["path"].split("/")[1:]
        ]
        parent = reconstructed
        for key in keys[:-1]:
            parent = parent[int(key)] if isinstance(parent, list) else parent[key]
        if operation["op"] == "remove":
            del parent[keys[-1]]
        else:
            parent[int(keys[-1]) if isinstance(parent, list) else keys[-1]] = operation[
                "value"
            ]
    assert reconstructed == changed
    assert packets[1]["root_updates"] == packets[2]["root_updates"]
    assert len(json.dumps(packets[1])) < len(json.dumps(packets[0])) / 2


def test_failed_image_delivery_cannot_commit_schema_or_decision_receipt(tmp_path):
    result, _ = execute_adapter(tmp_path, image_failure=True)
    assert result["firstError"] == "image failed"
    assert not result["state"]["delivered"]
    assert "registry" not in result
    assert result["emitted"] == []


def test_fetch_retry_without_delivery_ack_resends_schema_definitions(tmp_path):
    schema = {
        "properties": {"decision": {"$ref": "#/$defs/mode"}},
        "$defs": {"mode": {"type": "string"}},
    }
    result, _ = execute_adapter(
        tmp_path, schemas=[schema, schema], rounds=2, fetch_without_ack=True
    )
    packets = [v for v in result["emitted"] if "event" in v]
    assert [len(v["decision_schema"]["definitions_added"]) for v in packets] == [1, 1]


def execute_process_receipts(tmp_path, receipts, *, poll_error=None):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to execute the code-mode adapter")
    program = """const state = new Map(), emitted = [], waits = [], commands = [];
const load = k => state.get(k), store = (k,v) => state.set(k,v);
const text = v => emitted.push(v), image = () => {};
const receipts = RECEIPTS; let launches = 0;
const tools = {
 exec_command: async args => {launches++; commands.push(args.cmd); return receipts.shift();},
 write_stdin: async args => {
   waits.push(args.session_id);
   if (POLL_ERROR) throw new Error(POLL_ERROR);
   if (!receipts.length) throw new Error("Unexpected extra poll");
   return receipts.shift();
 },
 view_image: async () => {throw new Error("No image expected");}
};
store("hybrid_actor_event", {run:RUN, event_id:"local-0001", delivered:true});
const step = SOURCE;
(async () => {
 let error = null, replayError = null;
 try {await step({decision:{mode:"approve",steps:2}});} catch(e) {error=e.message;}
 if (error) {try {await step({decision:{mode:"approve",steps:2}});} catch(e) {replayError=e.message;}}
 console.log(JSON.stringify({launches,waits,commands,emitted,error,replayError,
   state:load("hybrid_actor_event"),diagnostic:load("hybrid_actor_transport_error")}));
})();""".replace("RECEIPTS", json.dumps(receipts)).replace(
        "POLL_ERROR", json.dumps(poll_error)
    )
    program = program.replace("RUN", json.dumps(str(tmp_path))).replace(
        "SOURCE", source(tmp_path)
    )
    result = subprocess.run(
        [node, "-e", program], check=True, capture_output=True, text=True, timeout=20
    )
    return json.loads(result.stdout)


def test_adapter_keeps_waiting_on_known_session_when_poll_omits_status(tmp_path):
    packet = json.dumps({"finished": True, "result": {"native_success": True}})
    result = execute_process_receipts(
        tmp_path,
        [
            {"session_id": 17, "output": ""},
            {"output": packet[:20]},
            {"exit_code": 0, "output": packet[20:]},
        ],
    )
    assert result["error"] is None
    assert result["launches"] == 1
    assert result["waits"] == [17, 17]
    assert result["state"]["finished"]


def test_adapter_explicit_exit_status_wins_over_retained_session_id(tmp_path):
    result = execute_process_receipts(
        tmp_path,
        [
            {"exit_code": 0, "session_id": 17, "output": '{"finished":true}'},
        ],
    )
    assert result["error"] is None
    assert result["launches"] == 1
    assert result["waits"] == []


@pytest.mark.parametrize("session_id", [0, 17])
def test_empty_nonzero_exit_is_structured_and_never_replayed(tmp_path, session_id):
    result = execute_process_receipts(
        tmp_path,
        [
            {"session_id": session_id, "output": ""},
            {"exit_code": 137, "output": ""},
        ],
    )
    error = json.loads(result["error"])
    assert error == result["diagnostic"]
    assert error["exit_code"] == 137
    assert error["session_id"] == session_id
    assert error["phase"] == "submit_and_wait"
    assert error["kind"] == "nonzero_exit"
    assert not error["output_present"]
    assert error["output_chars"] == 0
    assert error["submitted_event_id"] == "local-0001"
    assert not error["replay_allowed"]
    assert result["launches"] == 1
    assert result["waits"] == [session_id]
    assert not result["state"]["delivered"]
    assert "No successfully delivered current event" in result["replayError"]


def test_missing_process_handle_is_unknown_status_not_nonzero_exit(tmp_path):
    result = execute_process_receipts(tmp_path, [{"output": ""}])
    error = json.loads(result["error"])
    assert error["kind"] == "missing_exit_status_and_session"
    assert error["exit_code"] is None
    assert error["session_id"] is None
    assert error["operation"] == "exec_command"
    assert result["launches"] == 1
    assert result["waits"] == []


def test_poll_exception_preserves_submitted_receipt_and_diagnostics(tmp_path):
    result = execute_process_receipts(
        tmp_path,
        [{"session_id": 17, "output": "partial"}],
        poll_error="Unknown process 17",
    )
    error = json.loads(result["error"])
    assert error["kind"] == "tool_exception"
    assert error["operation"] == "write_stdin"
    assert error["session_id"] == 17
    assert error["output_chars"] == 7
    assert result["launches"] == 1
    assert "No successfully delivered current event" in result["replayError"]


def test_sigterm_recovery_launches_only_receipt_checked_wait_not_submit(tmp_path):
    result = execute_process_receipts(
        tmp_path,
        [
            {"session_id": 17, "output": ""},
            {"exit_code": 143, "output": ""},
            {"session_id": 18, "output": ""},
            {"exit_code": 143, "output": ""},
            {"exit_code": 0, "output": '{"finished":true}'},
        ],
    )
    assert result["error"] is None
    assert result["launches"] == 3
    commands = [shlex.split(command) for command in result["commands"]]
    assert sum("--decision-json" in argv for argv in commands) == 1
    assert sum("--event" in argv for argv in commands) == 1
    assert all(
        "--resume-event" in argv and "--resume-decision-json" in argv
        for argv in commands[1:]
    )
    assert all(
        argv[argv.index("--resume-event") + 1] == "local-0001" for argv in commands[1:]
    )
    assert result["state"]["finished"]


def test_sigterm_recovery_without_confirmed_receipt_reports_failure_not_resubmit(
    tmp_path,
):
    result = execute_process_receipts(
        tmp_path,
        [
            {"exit_code": 143, "output": ""},
            {"exit_code": 1, "output": "No confirmed submission receipt for recovery"},
        ],
    )
    error = json.loads(result["error"])
    assert error["kind"] == "nonzero_exit"
    assert error["operation"] == "exec_resume_wait"
    assert result["launches"] == 2
    assert (
        sum("--decision-json" in shlex.split(command) for command in result["commands"])
        == 1
    )
    assert "No successfully delivered current event" in result["replayError"]
