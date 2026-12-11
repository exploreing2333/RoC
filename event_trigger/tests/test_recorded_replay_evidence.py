"""Historical replay uses current evidence tools without changing its source."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from event_trigger.paths import PROJECT_ROOT
from synthetic_substeps import ArchiveFixture, CAMERAS
from test_evidence_api import pending, write, snapshot
from test_observation_comparison import setup_edges, compare, pixels, POINTS


def test_single_actor_replay_redelivers_landmarks_from_old_conversation(pending):
    """Old image receipts cannot suppress pixels for a fresh review recipient."""
    from test_evidence_api import sha

    p = pending
    for row, height in zip(p.rows, (0.94, 0.92, 0.95)):
        row["before_eef"] = row["after_eef"] = {
            "left": dict(position=[0.0, 0.0, height])
        }
    # Adjacent before/after identities are the same observation in real history.
    p.rows[1]["before_images"] = p.rows[0]["after_images"]
    p.rows[1]["before_eef"] = p.rows[0]["after_eef"]
    write(p.manifest, dict(episode_id="this-episode", transitions=p.rows))
    packet = json.loads((p.native / "input.json").read_text())
    packet["images"] = [
        dict(im, role="current_rgb") for im in p.rows[-1]["after_images"]
    ]
    # The historical low was attached to the original conversation, but is
    # absent from the new recipient until the current selector delivers it.
    packet["images"].append(dict(p.rows[1]["after_images"][0], role="fixed_low"))
    packet["mixed_control"] = dict(
        entry_step_id=1950,
        goals={"left": "press"},
        press_stroke=dict(arm="left", acks=[1951, 1952, 1959]),
    )
    write(p.native / "input.json", packet)
    p.event["input_sha256"] = sha(p.native / "input.json")
    write(p.native / "event.json", p.event)
    view = json.loads((p.folder / "view.json").read_text())
    view["input"] = packet
    view["view_images"] = packet["images"][:3]
    write(p.native / "presentation.json", view)
    (p.folder / "view.json").unlink()
    before = snapshot(p.root)
    spec = importlib.util.spec_from_file_location(
        "single_replay", PROJECT_ROOT / "tools/replay_delegated_input.py"
    )
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    dest = p.root.parent / "single_replay"
    replay.prepare(p.root, p.event["event_id"], dest)
    images = json.loads((dest / "snapshot.json").read_text())["view_images"]
    assert sum(im["role"] == "current_rgb" for im in images) == 3
    landmarks = [im for im in images if im["role"] != "current_rgb"]
    assert [(im["step_id"], im["camera"]) for im in landmarks] == [
        (1951, "cam_high"),
        (1952, "cam_high"),
        (1952, "cam_left_wrist"),
    ]
    assert snapshot(p.root) == before


def prepare(p):
    spec = importlib.util.spec_from_file_location(
        "current_replay", PROJECT_ROOT / "tools/replay_delegated_input.py"
    )
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    view = json.loads((p.folder / "view.json").read_text())
    view["view_images"] = [
        dict(im, role="current_rgb") for im in p.rows[-1]["after_images"]
    ]
    write(p.folder / "view.json", view)
    before = snapshot(p.root)
    dest = p.root.parent / "replay"
    replay.prepare(p.root, p.event["event_id"], dest)
    return replay, dest, before


def test_current_batch_and_comparison_preserve_source_and_future_boundary(pending):
    p = pending
    setup_edges(p)
    replay, dest, before = prepare(p)
    result = replay.query(
        dest,
        dict(
            kind="batch",
            requests=[
                compare(samples=True),
                dict(
                    kind="history",
                    steps=[1951, 1952],
                    camera="cam_high",
                    images=False,
                    fields=["executed_action"],
                ),
            ],
        ),
    )
    assert result["evidence"]["status"] == "ok", result
    measurement = result["data"]["results"][0]["data"]
    assert (
        measurement["summary"]["measured"] == 3
        and measurement["summary"]["maximum"]["displacement_px"] > 0.7
    )
    assert len(measurement["samples"]) == 3
    assert "forbidden_object_fact" not in json.dumps(result)
    assert (
        replay.query(dest, dict(kind="history", steps=[1960], camera="cam_high"))[
            "evidence"
        ]["error"]["code"]
        == "future_ack"
    )
    assert snapshot(p.root) == before
    assert not list(dest.glob("**/decision.json")) and not list(
        dest.glob("**/staged.json")
    )
    snap = json.loads((dest / "snapshot.json").read_text())
    assert "compare_observations" in snap["evidence_api"]["requests"]
    assert snap["standing_context"]["input_guide"] and snap["types_added"]


def test_substeps_and_unrecorded_detail_use_production_behavior(pending):
    p = pending
    counter = [0]

    def rgb():
        counter[0] += 1
        return {camera: pixels(0.85 if counter[0] == 2 else 0) for camera in CAMERAS}

    recorder = ArchiveFixture(
        p.root / "episode/rollout", "this-episode", lambda: 1952, 0.004, rgb
    )
    for tick in (1001, 1002, 1003):
        recorder.tick(tick)
    recorder.finish_ack()
    replay, dest, before = prepare(p)
    request = dict(
        kind="compare_observations",
        stream="substeps",
        steps=[1952],
        camera="cam_high",
        reference=dict(ack=1952, tick=1001),
        points=POINTS,
        samples=True,
    )
    result = replay.query(dest, request)
    assert result["data"]["summary"]["maximum"]["physics_step"] == 1002
    assert result["view_images"] == []
    missing = replay.query(
        dest, dict(kind="history", steps=[1952], camera="cam_high", stream="detail")
    )
    assert missing["evidence"]["error"]["code"] == "detail_not_recorded"
    assert snapshot(p.root) == before


@pytest.mark.parametrize("query", [True, False])
def test_replay_waits_for_same_process_and_never_redispatches(pending, query):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to execute the delivery helper")
    replay, dest, _ = prepare(pending)
    source = replay.helper(dest)
    script = """const values=new Map([['replay_view_delivered',true]]), emitted=[];
const load=k=>values.get(k),store=(k,v)=>values.set(k,v),text=v=>emitted.push(v),image=()=>{};
let executions=0,polls=0;
const tools={exec_command:async ()=>{executions++;return {session_id:19,output:'{"view_'};},
write_stdin:async a=>{if(a.session_id!==19||a.chars!==''||a.yield_time_ms!==60000)throw Error('Wrong wait');polls++;
return polls===1?{session_id:19,output:'images":'}:{exit_code:0,output:'[],"complete":true}'};}};
const helper=SOURCE;
(async()=>{await helper(DECISION,QUERY);if(executions!==1||polls!==2||!emitted[0].complete)throw Error('Delivery failed');})()
.catch(e=>{console.error(e);process.exitCode=1;});"""
    script = (
        script.replace("SOURCE", source)
        .replace("DECISION", "null" if query else '{mode:"approve"}')
        .replace("QUERY", '{kind:"history_index"}' if query else "null")
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
