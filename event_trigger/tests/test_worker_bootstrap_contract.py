"""Production bootstrap, truncated-main query guard and cross-worker stop."""

import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from event_trigger.launcher.worker_bootstrap import task, script
from event_trigger.launcher import delegation as d, bounded_delivery as wire
from event_trigger.launcher.evidence_recovery import classify
from event_trigger.launcher.local_channel import atomic
from test_evidence_transport import transport, supplement
from test_evidence_api import pending


def test_production_task_executes_the_same_large_view_bootstrap_without_extra_adapter(
    tmp_path,
):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for actual generated JS execution")
    native_task = d.worker_prompt(tmp_path, "worker-0000", "local-0000")
    body = re.search(r"```javascript\n(.*?)\n```", native_task, re.S).group(1)
    settings = json.loads(body.splitlines()[0].split("@exec:", 1)[1])
    assert settings["max_output_tokens"] == 32000
    assert body == script(d.worker_command(tmp_path, "worker-0000", "local-0000"))
    program = r"""
const storeMap=new Map(),store=(k,v)=>storeMap.set(k,v);
const outputs=[],pictures=[],text=x=>outputs.push(x),image=x=>pictures.push(x);
const source='async()=>{const warning="Warning: truncated output";text({delivery:{complete:true,ready:true},payload:"x".repeat(74000)});image("camera1");image("camera2");image("camera3");}';
const wire=JSON.stringify({source});let calls=0,polls=0;
const tools={exec_command:async options=>{calls++;if(options.max_output_tokens!==8000)throw Error('wrong inner budget');return{session_id:99,output:wire.slice(0,20)};},
write_stdin:async options=>{polls++;if(options.session_id!==99)throw Error('wrong process');return{exit_code:0,output:wire.slice(20)};}};
(async()=>{BODY
process.stdout.write(JSON.stringify({calls,polls,outputs,pictures,stored:storeMap.has('worker_helper')}));})();
""".replace("BODY", body)
    run = subprocess.run(
        [node, "-e", program], capture_output=True, text=True, check=True, timeout=10
    )
    result = json.loads(run.stdout)
    assert result["calls"] == 1 and result["polls"] == 1 and result["stored"]
    assert (
        len(result["outputs"][0]["payload"]) == 74000 and len(result["pictures"]) == 3
    )


def test_query_does_not_search_fields_before_main_public_delivery_is_proved(transport):
    p = transport
    rows = [json.loads(line) for line in p.log.read_text().splitlines()]
    # Retain valid images but truncate the public JSON text itself, as happened
    # with the default outer output budget in the failed native experiment.
    rows[0]["payload"]["output"][0]["text"] = rows[0]["payload"]["output"][0]["text"][
        :40
    ]
    p.log.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(wire.DeliveryIncomplete):
        supplement(p, dict(kind="fields", fields=["candidate_motion_columns"]))
    assert not list((p.folder / "supplements").glob("*/transport.json"))
    assert not (p.folder / "decision_attempt.json").exists()
    assert not (p.native / "decision.json").exists()


@pytest.mark.parametrize(
    "previous_kind,current_kind,blocked",
    [
        ("public_delivery", "public_delivery", True),
        ("context_retired", "public_delivery", False),
        ("public_delivery", "context_retired", False),
    ],
)
def test_repeated_cross_worker_initial_delivery_failure_stops_before_second_refresh(
    tmp_path, previous_kind, current_kind, blocked
):
    old = tmp_path / "delegation/events/local-0000"
    atomic(old / "recovery.json", dict(worker_id="worker-0000"))
    atomic(old / "delivery_incomplete.json", dict(kind=previous_kind))
    folder = tmp_path / "delegation/events/local-0001"
    atomic(
        folder / "delivery_incomplete.json",
        dict(event_id="local-0001", view_sha256="exact", kind=current_kind),
    )
    atomic(
        tmp_path / "delegation/active_worker.json",
        dict(worker_id="worker-0001", reviews=0),
    )
    event = dict(event_id="local-0001")
    prepared = dict(worker_id="worker-0001", view_sha256="exact")
    result = classify(tmp_path, event, prepared)
    assert (result["kind"] == "blocked") is blocked
    if blocked:
        assert (
            result["prior_worker_id"] == "worker-0000"
            and result["current_worker_id"] == "worker-0001"
        )
    assert not list(tmp_path.glob("**/staged.json")) and not list(
        tmp_path.glob("**/decision.json")
    )
