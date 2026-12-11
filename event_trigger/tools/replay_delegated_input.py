#!/usr/bin/env python3
"""Replay one recorded public review into a fresh worker, with no control channel.

Preparation reads a single episode's public view/input/schema. Worker operations
read that copied snapshot, query named fields, or validate a judgment's shape.
No operation imports a scene, calls relay, writes a native ticket, or executes
robot motion. A valid shape is not a native action/effect validation.
"""

from copy import deepcopy
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

from event_trigger.launcher.bounded_delivery import encoded, visible
from event_trigger.launcher.correction_context import press_constraints
from event_trigger.launcher.local_channel import atomic
from event_trigger.launcher.presentation import _resolve_input, present
from event_trigger.launcher.review_fields import press_field, project
from event_trigger.policy_agent.robodojo.io import InputError
from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_contract(packet):
    """Use today's schema on recorded public state, explicitly unlike frozen replay."""
    from event_trigger.engine import episode_tools
    from event_trigger.runtime import inspect_composition
    from event_trigger.engine.press_policy_trust import MODE, eligible
    from event_trigger.policy_agent.robodojo.skill.decision_contract import (
        DecisionTicket,
    )

    if not getattr(episode_tools, "_composition_installed", False):
        inspect_composition()
    updated = deepcopy(packet)
    if eligible(updated) and MODE not in updated["allowed_decisions"]:
        updated["allowed_decisions"].append(MODE)
    return updated, DecisionTicket(
        updated, episode_tools.tool_specs(hybrid_direct=True)
    ).schema


def prepare(source_run, event_id, output, *, use_current_contract=False):
    source_run, output = Path(source_run).resolve(), Path(output).resolve()
    if output.is_relative_to(source_run):
        raise ValueError("Read-only replay output must be outside its recorded episode")
    if not event_id.startswith("local-") or not event_id[6:].isdigit():
        raise ValueError("An exact recorded local event is required")
    output.mkdir(parents=True, exist_ok=False)
    native = source_run / "events" / event_id
    event = read(native / "event.json")
    if (
        event["event_id"] != event_id
        or sha(native / "input.json") != event["input_sha256"]
    ):
        raise ValueError("Recorded public input does not match its immutable ticket")
    original_path = source_run / "delegation/events" / event_id / "view.json"
    original = read(
        original_path if original_path.exists() else native / "presentation.json"
    )
    packet = _resolve_input(
        source_run, event, read(native / "input.json"), output / "resolved"
    )
    packet["press_motion_constraints"] = press_field(packet, press_constraints(packet))
    schema = read(native / "schema.json")
    if use_current_contract:
        atomic(output / "recorded_schema.json", schema)
        atomic(output / "recorded_public_state.json", packet)
        packet, schema = current_contract(packet)
        if packet.get(
            "task_completion_review"
        ) is not None or "verify_completion" in packet.get("allowed_decisions", []):
            from event_trigger.launcher.stage_memory import completion_evidence

            provenance = completion_evidence(source_run, packet["step_id"])
            if provenance:
                packet["accepted_stage_outcomes"] = provenance
    from event_trigger.paths import PROJECT_ROOT
    from event_trigger.policy_agent.robodojo.skill.instruction_delivery import (
        InstructionDelivery,
    )

    shutil.copytree(PROJECT_ROOT / "skills/hybrid-policy", output / "episode/agent")
    packet = InstructionDelivery().prepare(packet, output / "episode/agent")
    candidates = [
        dict(im) for im in packet.get("images", []) if im.get("role") == "current_rgb"
    ]
    if len(candidates) != 3 and packet.get("observation_path"):
        candidates = [
            dict(im, role="current_rgb")
            for im in read(Path(packet["observation_path"]))["images"]
        ]
    if len(candidates) != 3:
        candidates = deepcopy(original["view_images"])
    experience = source_run / "episode/rollout/experience/manifest.json"
    if experience.exists():
        from event_trigger.history_io import read_transitions

        rows = [
            r
            for r in read_transitions(experience)
            if r["after_step_id"] <= event["step_id"]
        ]
        if use_current_contract:
            from event_trigger.engine.press_reference import attach

            attach(packet, rows)
        if packet.get("mixed_control", {}).get("press_stroke"):
            from event_trigger.policy_agent.robodojo.skill.interaction_images import (
                InteractionImages,
            )

            # This is a fresh recipient. Historical images marked delivered in
            # the old conversation are not present here. Use the production
            # selector against exactly the current images we will attach.
            candidates += InteractionImages().prepare(
                dict(packet, images=deepcopy(candidates)), rows, current_attached=True
            )
    # Copy only the actual public RGB selected for this recorded review. Input
    # state paths stay descriptive; workers have no general-path read interface.
    images = []
    seen = set()
    for n, item in enumerate(candidates):
        source = Path(item["path"]).resolve()
        if not source.is_relative_to(source_run) or not source.is_file():
            raise ValueError("Recorded image must belong to this same episode")
        key = (item["camera"], sha(source))
        if key in seen:
            continue
        seen.add(key)
        target = output / "images" / (str(n) + ".png")
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        images.append(dict(item, path=str(target), sha256=sha(target)))
    packet["images"] = images
    atomic(output / "events" / event_id / "event.json", event)
    review = present(
        output,
        dict(
            event=event,
            input=packet,
            decision_schema=schema,
            view_images=images,
            context_generation=event.get("context_generation", 0),
        ),
    )
    review = project(review, packet)
    snapshot = visible(review)
    snapshot["view_images"] = images
    snapshot["delivery"] = dict(
        protocol="readonly_replay_v1", complete=True, ready=True, event_id=event_id
    )
    snapshot["replay"] = dict(
        read_only=True,
        physical_dispatch=False,
        contract="current" if use_current_contract else "recorded",
        event_id=event_id,
        step_id=event["step_id"],
        instruction="Judge this supplied current public review using its full current contract. "
        "Submit one complete judgment through the helper. The harness checks only "
        "shape and never executes a control operation or verifies an object outcome.",
    )
    atomic(output / "snapshot.json", snapshot)
    atomic(output / "view.json", review)
    atomic(output / "schema.json", schema)
    manifest = dict(
        source_run=str(source_run),
        source_event_id=event_id,
        source_input_sha256=event["input_sha256"],
        snapshot_sha256=sha(output / "snapshot.json"),
        view_sha256=sha(output / "view.json"),
        schema_sha256=sha(output / "schema.json"),
        images=[dict(path=item["path"], sha256=item["sha256"]) for item in images],
        physical_dispatch=False,
        native_control_channel_available=False,
    )
    manifest["contract"] = "current" if use_current_contract else "recorded"
    if use_current_contract:
        manifest.update(
            recorded_schema_sha256=sha(output / "recorded_schema.json"),
            recorded_public_state_sha256=sha(output / "recorded_public_state.json"),
        )
    atomic(output / "manifest.json", manifest)
    return dict(
        replay=str(output),
        image_count=len(images),
        text_chars=len(encoded(snapshot)),
        read_only=True,
        native_control_channel_available=False,
    )


def bound(root):
    root = Path(root).resolve()
    manifest = read(root / "manifest.json")
    for name in ("snapshot", "view", "schema"):
        if sha(root / (name + ".json")) != manifest[name + "_sha256"]:
            raise ValueError("Immutable replay " + name + " changed")
    for image in manifest["images"]:
        if sha(image["path"]) != image["sha256"]:
            raise ValueError("Immutable replay RGB changed")
    thread = os.environ.get("CODEX_THREAD_ID")
    if not thread:
        raise ValueError("An actual fresh worker thread is required")
    recipient = root / "recipient.json"
    if recipient.exists() and read(recipient)["thread_id"] != thread:
        raise ValueError(
            "Replay belongs to another worker; prepare an independent copy"
        )
    if not recipient.exists():
        atomic(recipient, dict(thread_id=thread, read_only=True))
    return root


def helper(root):
    root = Path(root).resolve()
    argv = [sys.executable, str(Path(__file__).resolve()), "--replay", str(root)]
    prefix = shlex.join(
        ["env", "PYTHONPATH=" + str(Path(__file__).resolve().parents[1] / "src"), *argv]
    )
    return r"""async (decision=null, query=null) => {
  const quote=x=>"'"+x.replaceAll("'", "'\\''")+"'";
  if (decision !== null && query !== null) throw new Error('Select judgment or read-only query');
  if ((decision !== null || query !== null) && !load('replay_view_delivered'))
    throw new Error('The complete initial view and images are required');
  const suffix = decision !== null ? ' --action submit --decision-json '+quote(JSON.stringify(decision))
    : query !== null ? ' --action fields --fields-json '+quote(JSON.stringify(query)) : ' --action view';
  let r=await tools.exec_command({cmd:PREFIX+suffix,max_output_tokens:32000,yield_time_ms:30000});
  let output=r.output||'';
  while (!Number.isInteger(r.exit_code)) {
    if (!Number.isInteger(r.session_id)) throw new Error('Missing replay process receipt; no redispatch');
    r=await tools.write_stdin({session_id:r.session_id,chars:'',max_output_tokens:32000,yield_time_ms:60000});
    output+=r.output||'';
  }
  if (r.exit_code !== 0)
    throw new Error('Read-only replay output failed or was incomplete: '+output.slice(-1000));
  const value=JSON.parse(output);
  if (decision===null && query===null) {
    const results=await Promise.allSettled(value.view_images.map(i=>tools.view_image({path:i.path,detail:'original'})));
    if (results.some(r=>r.status!=='fulfilled')) throw new Error('Incomplete replay images');
    text(value); for (const r of results) image(r.value.image_url,'original');
    store('replay_view_delivered',true);
  } else {
    const results=await Promise.allSettled((value.view_images||[]).map(i=>tools.view_image({path:i.path,detail:'original'})));
    if (results.some(r=>r.status!=='fulfilled')) throw new Error('Incomplete replay supplement images');
    text(value); for (const r of results) image(r.value.image_url,'original');
  }
}""".replace("PREFIX", json.dumps(prefix))


def query(root, request):
    from event_trigger.launcher.replay_access import query as production_evidence_replay

    return production_evidence_replay(root, request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action",
        choices=["prepare", "worker-task", "helper", "view", "fields", "submit"],
        required=True,
    )
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--event")
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--fields-json")
    parser.add_argument("--decision-json")
    parser.add_argument(
        "--current-contract",
        action="store_true",
        help="Explicitly rebuild current schema on recorded public state; not frozen-contract replay",
    )
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(
            args.source_run,
            args.event,
            args.replay,
            use_current_contract=args.current_contract,
        )
    elif args.action == "worker-task":
        from event_trigger.launcher.worker_bootstrap import task

        command = shlex.join(
            [
                "env",
                "PYTHONPATH=" + str(Path(__file__).resolve().parents[1] / "src"),
                sys.executable,
                str(Path(__file__).resolve()),
                "--action",
                "helper",
                "--replay",
                str(args.replay.resolve()),
            ]
        )
        result = dict(
            task=task(command)
            + "\nThe helper in this replay is a read-only validator without native submission or motion interfaces. "
            "After receiving valid_shape, final a brief result; do not continue control.",
            bootstrap_template="production_worker_bootstrap_v1",
            read_only=True,
        )
    else:
        root = bound(args.replay)
        if args.action == "helper":
            from event_trigger.launcher.local_actor import bind_actor
            from event_trigger.launcher.latest import load_profile

            bind_actor(root, load_profile()["sessions_root"])
            result = dict(source=helper(root), read_only=True)
        elif args.action == "view":
            result = read(root / "snapshot.json")
        elif args.action == "fields":
            request = json.loads(args.fields_json)
            result = query(root, request)
        else:
            decision = json.loads(args.decision_json)
            try:
                validate_shape(dict(decision=decision), read(root / "schema.json"))
                result = dict(
                    valid_shape=True,
                    read_only=True,
                    physical_dispatch=False,
                    native_action_validation=False,
                    native_task_success_verified=False,
                )
            except InputError as error:
                result = dict(
                    valid_shape=False,
                    error=str(error),
                    read_only=True,
                    physical_dispatch=False,
                )
            atomic(root / "judgment.json", dict(decision=decision, result=result))
    print(encoded(result))


if __name__ == "__main__":
    main()
