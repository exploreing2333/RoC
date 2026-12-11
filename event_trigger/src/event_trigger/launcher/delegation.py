"""Bounded decision workers, one persistent coordinator and one execution owner.

No model client is created here. The caller uses its existing collaboration
tools. Workers only stage complete judgments; the coordinator relays them to the
unchanged native decision loop after exact evidence/identity checks.
"""

from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import time

from .local_channel import LocalChannel, atomic
from .local_actor import bind_actor
from .presentation import _resolve_input, present
from .delegated_usage import DelegatedUsage


class StaleReview(ValueError):
    pass


class StaleView(ValueError):
    pass


WORKER_INPUT_POLICY = (
    "Write public reasons, assessments and notes in English; preserve provider subtask labels and protocol identifiers verbatim. "
    "The helper reads fixed pages internally and delivers all pages/images together without waking the model per page. "
    "Internal reconstruction preserves current decision fields; new_execution_segments explicitly indexes undelivered history details in the bound original view. Do not inherit dynamic state from old candidates. "
    'Start every functions.exec with // @exec: {"max_output_tokens":32000,"yield_time_ms":60000}. '
    "For a running cell, use functions.wait on that same cell with yield_time_ms:300000 and max_tokens:32000; it returns as soon as the event is ready. "
    "Keep waiting on that cell; do not poll at1000/10000ms, restart the helper or resend decisions. "
    "Edit offsets interpolate over the selected prefix: target_i=candidate_i+(i/steps)*delta_position. "
    "Only the last step receives the full offset; the first receives delta/steps. Do not treat the endpoint rise as a full offset on every step. "
    "Call helper(complete_decision) only after delivery.complete=true, ready=true and all images are visible; pages are already reconstructed. "
    "Judge the exact current candidate. Submit the motion-only form for an aligned ordinary approval when offered. "
    "Do not reread complete current/schema/NOTES packets or print helper/keys. Read current_review first. "
    "Candidate columns and units are input.system0_proposal.candidate_motion_columns/candidate_motion_units beside motion. "
    "press_motion_constraints always includes status/applicable/reason/value; not_applicable means inapplicable here, not a missing packet or required host field. "
    'Locate current fields only through helper(null,{kind:"fields",fields:["press_motion_constraints","candidate_motion_columns"]}). '
    "It returns present/not_applicable/missing; instructions supplies rules, not current values. Report a specific defect only for missing fields; never guess them. "
    "Choose evidence yourself without forced batches, groups or image-count limits. "
    'Read history only through the same helper(null,{kind:"history",range:[ACTUAL_START_ACK,ACTUAL_END_ACK],cameras:["cam_left_wrist"]}). '
    "Alternatively select any actual ACKs with steps, native cameras, crop/scale and public robot fields; images:false reads actions only. "
    "history_index is optional navigation. Ranges retain every ACK without automatic sampling. Capacity overflow returns estimates for your own adjustment, never silent truncation. "
    "Successfully delivered original images or identical crops are reused; history lookup does not finish the current judgment. "
    "Capacity estimates request an adjusted query, not evidence recovery, final or suspension. "
    'Find the interface through helper(null,{kind:"instructions",section:"history"}); do not invent reader argv, PATH, strip files or explore with --help/keys. '
    "Evidence lookup is read-only, not decision submission. Correct ordinary query errors using the returned schema while retaining the scene and exact candidate. "
    "Visual uncertainty is not missing transport and cannot justify final needs_evidence or ending the judgment. "
    "Preserve an uncertain outcome in the offered assessment and judge the current candidate. An aligned candidate may receive a shorter prefix. "
    "Local edit/EEF still requires the original observed-failure or misaligned-next-intent gate and an explicit observation purpose when appropriate. "
    "Poor visibility proves neither failure, success nor a need to press again; never bypass original takeover, completion or action checks. "
    "Continue the original judgment after same-worker read-only history lookup. Only an actual tool-delivery fault permits final needs_evidence with event_id and the specific query. "
    "If the helper returns needs_evidence_recovery, final that status for the explicit read-only host recovery; never resend an old decision. "
    "Previous judgments are not object facts. Real host control-contract errors still end the attempt; never guess host-mapped fields. "
    "validation_context contains the original unexecuted judgment and host rejection receipt: correct only that transaction, without treating rejected claims as facts. "
    "When press_motion_constraints.applicable=true, value contains actual robot-candidate prerequisites. Measure descent against the current/highest EEF, not an old contact low point. "
    "budget_blocked/evidence_blocked stops new model calls: final only that brief status, without new evidence, restart or action submission. "
    "A worker may span multiple interaction windows within one stage; native owner/mixed state and the current contract remain authoritative. "
    "Default: one worker per subtask, ending immediately after the old-outcome/suitable-successor semantic commit, never at a review count or 64k threshold. "
    "For ordinary stages, own only the current committed subtask occurrence. Keep task_progress local to this occurrence; do not repeatedly restate or replan the entire task. "
    "Use ordered brief subtask_memory and its provenance only for necessary count/order constraints and successor suitability. The coordinator maintains overall progress and record locations. "
    "Terminal whole-task review still checks the supplied accepted-stage provenance and actual final evidence under the original completion contract; an unverified accepted stage is not a verified physical success. "
    "Identify subtasks by committed occurrence, not deduplicated text. An identical successor label is a new occurrence, so finish the old worker after commit. "
    "A global task may accumulate repeated single-occurrence subtasks; a larger global count does not make the current single-occurrence goal wrong. "
    "Never use repair_semantics to turn a valid single-occurrence goal into grouped repetitions or merge unexecuted successors merely because the global count is larger. "
    "Every new occurrence must independently judge, execute and verify its own actions; old approvals, press facts and interaction windows cannot count as its execution. "
)


WORKER_NAVIGATION_POLICY = (
    "Submit only after delivery.complete/ready and visible images. "
    "press_motion_constraints=status/applicable/reason/value; not_applicable is complete. Optional fields queries recover missing values; instructions supplies rules. Never guess host fields. "
    "Edit target_i=candidate_i+(i/steps)*delta_position: first delta/steps, last full delta. "
    "Capacity overflow requires adjusted selection, not recovery/final. "
    "validation_context is the rejected unexecuted transaction, not facts. Press descent uses current/highest EEF, not an old contact low. "
    "reused_images is proved same-worker/context pixels, never approval. budget_blocked/evidence_blocked: final only; no calls/evidence/restart/submission."
)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings(root):
    config = read(Path(root) / "config.json")
    if config.get("agent", {}).get("decision_mode") != "delegated_v2":
        raise ValueError("This run did not select delegated decisions")
    return config


def worker_spawn_contract(root):
    """The collaboration caller must use this run's actual model settings."""
    agent = read(Path(root) / "config.json").get("agent", {})
    model, effort = agent.get("model", "gpt-6.1-sol"), agent.get("effort", "xhigh")
    if (
        not isinstance(model, str)
        or not model.strip()
        or effort not in ("low", "medium", "high", "xhigh", "max", "ultra")
    ):
        raise ValueError(
            "A configured worker model and supported reasoning effort are required"
        )
    return dict(model=model, reasoning_effort=effort)


def identity():
    value = os.environ.get("CODEX_THREAD_ID")
    if not value or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Actual existing CODEX_THREAD_ID is required")
    return value


def register(root, role, worker_id=None):
    root = Path(root)
    thread = identity()
    slot = root / "delegation/agents" / thread
    slot.mkdir(parents=True, exist_ok=True)
    from .latest import load_profile

    bind_actor(slot, load_profile()["sessions_root"])
    binding = read(slot / "actor_binding.json")
    if (
        binding.get("role", role) != role
        or binding.get("worker_id", worker_id) != worker_id
    ):
        raise ValueError("Agent identity already has another role")
    binding.update(role=role, worker_id=worker_id)
    atomic(slot / "actor_binding.json", binding)
    return binding


def coordinator(root):
    settings(root)
    from .latest import load_profile

    bind_actor(root, load_profile()["sessions_root"])
    register(root, "coordinator")
    return identity()


def current(root, event_id):
    root = Path(root)
    event = read(root / "current_event.json")
    if (
        event["event_id"] != event_id
        or (root / "events" / event_id / "retired.json").exists()
    ):
        raise StaleReview("Review retired or superseded; never replay")
    if event != read(root / "events" / event_id / "event.json"):
        raise ValueError("Current ticket differs from its immutable native event")
    if sha(event["input_path"]) != event["input_sha256"]:
        raise ValueError("Immutable event evidence changed")
    return event


def resolved(root, event):
    directory = (
        Path(root) / "delegation/resolved" / str(event.get("context_generation", 0))
    )
    directory.mkdir(parents=True, exist_ok=True)
    return _resolve_input(Path(root), event, read(event["input_path"]), directory)


def worker_directory(root, worker_id):
    if not re.fullmatch(r"worker-[0-9]{4,}", worker_id):
        raise ValueError("Invalid decision worker identity")
    return Path(root) / "delegation/workers" / worker_id


def native_key(packet, generation):
    scope, goal = packet.get("mixed_control") or {}, packet.get("system05") or {}
    return [
        generation,
        packet.get("owner"),
        goal.get("instance_id"),
        (packet.get("takeover") or {}).get("takeover_id"),
    ]


def assign(root, event):
    root = Path(root)
    path = root / "delegation/events" / event["event_id"] / "assignment.json"
    if path.exists():
        return read(path)
    packet = resolved(root, event)
    active_path = root / "delegation/active_worker.json"
    active = read(active_path) if active_path.exists() else None
    key = native_key(packet, event.get("context_generation", 0))
    from .correction_context import correction_context

    correction = correction_context(root, event, active, packet)
    if correction and active["window_key"][1:] != key[1:]:
        raise ValueError(
            "Native correction cannot change control owner, goal or recovery"
        )
    options = settings(root)["agent"].get("delegation", {})
    from .stage_memory import lifetime

    stage_lifetime = lifetime(root) == "subtask"
    committed_idx = (packet.get("system05") or {}).get("committed_idx")
    subtask_identity = (
        ["committed_idx", committed_idx]
        if type(committed_idx) is int
        else ["instance_id", key[2]]
    )
    limit = options.get("max_reviews_per_worker", 12)
    if not stage_lifetime and (type(limit) is not int or limit < 1):
        raise ValueError("max_reviews_per_worker must be a positive integer")
    tokens = 0
    if active and active.get("thread_id"):
        snapshot = (
            root / "delegation/agents" / active["thread_id"] / "usage_cursor.json"
        )
        if snapshot.exists():
            latest = read(snapshot).get("provider_latest") or {}
            tokens = latest.get("last", {}).get("input_tokens", 0)
    if stage_lifetime and key[2] is None:
        raise ValueError("A subtask worker requires the actual native stage instance")
    reuse = bool(
        correction
        or (
            active
            and (
                active.get("subtask_identity", ["instance_id", active["window_key"][2]])
                == subtask_identity
                if stage_lifetime
                else active["window_key"] == key
                and active["reviews"] < limit
                and tokens < options.get("max_worker_input_tokens", 64000)
            )
        )
    )
    if not reuse:
        number = len(list((root / "delegation/workers").glob("worker-*")))
        active = dict(
            worker_id=f"worker-{number:04d}",
            window_key=key,
            subtask_identity=subtask_identity,
            reviews=0,
            thread_id=None,
            instruction_sent=[],
            native_compactions=0,
        )
        worker_directory(root, active["worker_id"]).mkdir(parents=True)
    elif correction or stage_lifetime:
        active["window_key"] = key
        active["subtask_identity"] = subtask_identity
    assignment = dict(
        event_id=event["event_id"],
        index=event["index"],
        input_sha256=event["input_sha256"],
        worker_id=active["worker_id"],
        reuse_worker=reuse,
        window_key=key,
        coordinator_thread_id=identity(),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    if correction:
        assignment["correction_of_event_id"] = correction["previous_event_id"]
    atomic(path, assignment)
    atomic(active_path, active)
    return assignment


def worker_command(root, worker_id, event_id):
    command = shlex.join(
        [
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
            "delegate",
            "--action",
            "worker-helper",
            "--run",
            str(root),
            "--worker",
            worker_id,
            "--event",
            event_id,
        ]
    )
    source = Path(__file__).resolve().parents[2]
    command = "env " + shlex.quote("PYTHONPATH=" + str(source)) + " " + command
    return command


def worker_prompt(root, worker_id, event_id):
    from .worker_bootstrap import task

    result = task(worker_command(root, worker_id, event_id))
    from .coordinator_lifecycle import enabled

    if enabled(root):
        result += (
            "\nThis episode uses event-wakeup scheduling. Only when ready to final window_done/finished/needs_evidence/needs_evidence_recovery/budget_blocked/evidence_blocked/a real fatal error, "
            "first wake your direct parent coordinator using collaboration.followup_task. Prefer the helper-returned "
            "coordinator_callback.target; if unavailable, remove the final component of your actual canonical agent path to obtain your direct parent. "
            f"Send routing metadata only: worker_id={worker_id}, first_event_id={event_id} and ending status; do not send judgment text/images. "
            "Immediately final the original status after followup; do not wait for the coordinator, participate in the next worker or create agents. "
            "Ordinary within-stage judgments or evidence lookup do not wake the parent. If followup was explicitly refused only because all concurrency slots were occupied, wait 20 seconds in an ordinary tool and retry. "
            "Never resend an uncertain followup; final the actual error. Callbacks manage lifecycle only, never control judgments or action replay."
        )
    return result


def step(root, completed=None):
    root = Path(root).resolve()
    coordinator(root)
    after = -1
    if completed:
        if not re.fullmatch(r"local-[0-9]{4,}", completed):
            raise ValueError("Invalid completed event")
        event = read(root / "events" / completed / "event.json")
        after = event["index"]
        if not (root / "events" / completed / "retired.json").exists():
            relay(root, event)
    while True:
        for name in ("result.json", "failure.json", "operator_cancelled.json"):
            if (root / name).exists():
                DelegatedUsage(root).refresh()
                return dict(finished=True, record_path=str(root / name))
        path = root / "current_event.json"
        if path.exists():
            event = read(path)
            if (
                event["index"] > after
                and not (root / "events" / event["event_id"] / "retired.json").exists()
            ):
                from .delegated_budget import require_admission

                require_admission(root, "route_next_review", role="decision_worker")
                assignment = assign(root, event)
                result = dict(
                    finished=False,
                    event_id=event["event_id"],
                    step_id=event["step_id"],
                    worker_id=assignment["worker_id"],
                    reuse_worker=assignment["reuse_worker"],
                    worker_spawn=worker_spawn_contract(root),
                    worker_task=worker_prompt(
                        root, assignment["worker_id"], event["event_id"]
                    )
                    if not assignment["reuse_worker"]
                    else None,
                    instruction="Spawn one worker for this whole window, then immediately call coordinator helper(worker_id, first_event_id). The local pump waits, relays each newly judged exact ticket and routes next views without model handshakes; it returns only after window end and worker final. Never read full evidence or decision contents.",
                )
                from .stage_memory import lifetime, publish

                if lifetime(root) == "subtask":
                    cards = publish(root)
                    result["subtask_memory"] = cards[
                        -1:
                    ]  # Parent already retains older stage keys.
                    result["subtask_memory_path"] = str(
                        root / "delegation/subtask_memory.json"
                    )
                return result
        time.sleep(0.2)


def acknowledged_memory(root, packet):
    root = Path(root)
    notes = root / "episode/agent/NOTES.md"
    rows = []
    for event_id, body in re.findall(
        r"<!-- accepted-decision:([^>]+) -->\s*```json\n(.*?)\n```",
        notes.read_text() if notes.exists() else "",
        re.S,
    ):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", event_id):
            raise ValueError("Invalid accepted public decision record identity")
        row = json.loads(body)
        if row["acknowledged_operation"]["end_step"] > packet["step_id"]:
            raise ValueError("Future ACK in public working memory")
        row = dict(row, record_id=event_id)
        directory = root / "delegation/memory"
        directory.mkdir(parents=True, exist_ok=True)
        atomic(directory / (event_id + ".json"), row)
        rows.append(row)
    stage = (packet.get("system05") or {}).get("instance_id")
    corrections = [
        i
        for i, row in enumerate(rows)
        if row["stage"].get("instance_id") == stage
        and row["decision"].get("mode") in ("edit", "eef")
    ]
    selected = sorted(
        set(list(range(max(0, len(rows) - 2), len(rows))) + corrections[-2:])
    )
    from .stage_memory import lifetime, publish

    subtask_lifetime = lifetime(root) == "subtask"
    if subtask_lifetime:
        current_rows = [
            i for i, row in enumerate(rows) if row["stage"].get("instance_id") == stage
        ]
        selected = sorted(set(current_rows[-2:] + corrections[-2:]))
    active_path = root / "delegation/active_worker.json"
    active = read(active_path) if active_path.exists() else {}
    through = active.get("memory_through", -1)
    entries = [rows[i] for i in selected] if through < 0 else []
    acknowledged = (
        [
            dict(
                record_id=row["record_id"],
                acknowledged_operation=row["acknowledged_operation"],
            )
            for row in rows
            if row["acknowledged_operation"]["end_step"] > through
        ]
        if through >= 0
        else []
    )
    # The native gate retains its full actual segment history. This finite index
    # is navigation, never a count/evidence substitute for takeover eligibility.
    index = [
        dict(
            record_id=rows[i]["record_id"],
            acknowledged_operation=rows[i]["acknowledged_operation"],
            stage=rows[i]["stage"],
            mode=rows[i]["decision"]["mode"],
            subgoal=rows[i]["decision"].get("assessment", {}).get("current_subgoal"),
            execution_status=rows[i]["decision"]
            .get("assessment", {})
            .get("execution_status"),
            target_sha256=hashlib.sha256(
                json.dumps(rows[i]["decision"].get("target"), sort_keys=True).encode()
            ).hexdigest(),
        )
        for i in corrections[-8:]
        if rows[i]["acknowledged_operation"]["end_step"] > through
    ]
    result = dict(
        entries=entries,
        new_acknowledgments=acknowledged,
        correction_index=index,
        older_records_available=len(corrections) > 8,
        directory=str(root / "delegation/memory"),
        notes_path=str(notes),
        since_ack=through,
        meaning="Delta of accepted public judgments and actual ACK intervals, at most four full records. "
        "The first worker view includes latest two judgments plus latest two stage corrections. "
        "ACKs and judgments do not prove object outcomes. Full records are directory/<record_id>.json; "
        "retrieve only relevant records if needed. Native allowed_decisions and current System0.5 remain authoritative.",
    )
    if subtask_lifetime and through < 0:
        result["completed_subtask_keys"] = publish(root)
        result["subtask_memory_path"] = str(root / "delegation/subtask_memory.json")
        result["meaning"] = (
            "Current-stage accepted judgments and actual ACKs only. Prior-stage key receipts are "
            "brief actor-accepted summaries, not GT. Full stage receipts are directory/<record_id>.json; "
            "use the same record query for their supplied IDs. Detailed older actions/images remain "
            "queryable on demand. Retain useful recent history within this subtask; only new data is delivered."
        )
    return result


def view(root, worker_id, event_id, recovery_token=None):
    root = Path(root)
    current(root, event_id)
    folder = root / "delegation/events" / event_id
    with (folder / "decision.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "staged.json").exists():
            raise ValueError("Cannot replace evidence after staging a judgment")
        recovery = (
            read(folder / "recovery.json")
            if (folder / "recovery.json").exists()
            else None
        )
        if recovery and recovery.get("phase") == "awaiting_refresh":
            if recovery_token != recovery["token"]:
                raise StaleView(
                    "The old view is retired; use the bound read-only recovery command"
                )
            prepared = read(folder / "prepared.json")
            if (
                prepared["worker_id"] != worker_id
                or prepared["thread_id"] != identity()
            ):
                raise ValueError(
                    "Only the actual original worker can refresh its retired view"
                )
            active = read(root / "delegation/active_worker.json")
            active.update(
                instruction_sent=[], causal_anchor_sent=False, memory_through=-1
            )
            atomic(root / "delegation/active_worker.json", active)
            cache = (
                worker_directory(root, worker_id) / "presentation/delivery_cache.json"
            )
            cache.unlink(missing_ok=True)
        elif recovery_token:
            raise ValueError("Recovery token is not pending on this exact review")
        result = _view(root, worker_id, event_id, delivery_epoch=recovery_token)
        if recovery_token:
            recovery["phase"] = "refreshed"
            atomic(folder / "recovery.json", recovery)
        return result


def _view(root, worker_id, event_id, delivery_epoch=None):
    root = Path(root).resolve()
    settings(root)
    event = current(root, event_id)
    assignment = read(root / "delegation/events" / event_id / "assignment.json")
    if assignment["worker_id"] != worker_id:
        raise ValueError("Worker is not assigned to this exact review")
    binding = register(root, "decision_worker", worker_id)
    active_path = root / "delegation/active_worker.json"
    active = read(active_path)
    if active["worker_id"] != worker_id or active.get("thread_id") not in (
        None,
        identity(),
    ):
        raise ValueError("Another worker/thread is active")
    active["thread_id"] = identity()
    from .delegated_budget import require_admission

    require_admission(root, "current_view", role="decision_worker")
    DelegatedUsage(root).refresh()
    own = read(root / "delegation/agents" / identity() / "controller_token_usage.json")
    compacted = own.get("context_compaction_generation", 0)
    if compacted != active.get("native_compactions", 0):
        active["instruction_sent"] = []
        active["causal_anchor_sent"] = False
        active["memory_through"] = -1
        cache = worker_directory(root, worker_id) / "presentation/delivery_cache.json"
        cache.unlink(missing_ok=True)
    from event_trigger.policy_agent.robodojo.skill.instruction_delivery import (
        InstructionDelivery,
    )
    from event_trigger.policy_agent.robodojo.skill.interaction_images import (
        InteractionImages,
    )

    packet = resolved(root, event)
    if packet.get(
        "task_completion_review"
    ) is not None or "verify_completion" in packet.get("allowed_decisions", []):
        from .stage_memory import completion_evidence

        provenance = completion_evidence(root, packet["step_id"])
        if provenance:
            packet["accepted_stage_outcomes"] = provenance
    from .correction_context import correction_context, press_constraints

    correction = correction_context(root, event, active, packet)
    if correction:
        packet["validation_context"] = correction
    from .review_fields import press_field, project

    packet["press_motion_constraints"] = press_field(packet, press_constraints(packet))
    delivery = InstructionDelivery()
    delivery.sent = set(active["instruction_sent"])
    packet = delivery.prepare(packet, root / "episode/agent")
    # A new recipient always receives the current three views, even if the
    # transport's prior recipient had already seen identical current pixels.
    images = [
        dict(item)
        for item in packet.get("images", [])
        if item.get("role") == "current_rgb"
    ]
    if len(images) != 3:
        observation = read(packet["observation_path"])
        images = [dict(item, role="current_rgb") for item in observation["images"]]
    landmark_images = [
        dict(item)
        for item in packet.get("images", [])
        if item.get("role") != "current_rgb"
    ]
    if (active["reviews"] == 0 or delivery_epoch) and packet.get(
        "mixed_control", {}
    ).get("press_stroke"):
        manifest = read(root / "episode/rollout/experience/manifest.json")
        landmark_images = InteractionImages().prepare(
            packet, manifest["transitions"], current_attached=True
        )
    images += landmark_images
    views, seen = [], set()
    for item in images:
        key = (item.get("camera"), sha(item["path"]))
        if key in seen:
            continue
        seen.add(key)
        views.append(
            dict(
                path=item.get("codex_preview", {}).get("path", item["path"]),
                camera=item.get("camera"),
                role=item.get("role"),
            )
        )
    packet["images"] = images
    if active["reviews"] == 0 or delivery_epoch:
        packet["acknowledged_working_memory"] = acknowledged_memory(root, packet)
    wrapper = dict(
        event={
            k: event[k]
            for k in ("event_id", "index", "step_id", "input_path", "schema_path")
        },
        input=packet,
        decision_schema=read(event["schema_path"]),
        view_images=views,
        context_generation=event.get("context_generation", 0),
    )
    result = present(root, wrapper, recipient=worker_id)
    result = project(result, packet)
    result["worker_binding"] = dict(
        worker_id=worker_id,
        thread_id=identity(),
        event_id=event_id,
        input_sha256=event["input_sha256"],
        native_compactions=compacted,
        delivery_epoch=delivery_epoch,
    )
    directory = root / "delegation/events" / event_id
    # Fresh workers also receive the causal before side of the last actual ACK.
    # Current RGB is its after side; no auxiliary simulation or object truth.
    if not active.get("causal_anchor_sent") and packet.get("step_id", 0) > 0:
        anchor = (
            root
            / "episode/rollout/experience/transitions"
            / f"step_{packet['step_id']:06d}"
        )
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            path = anchor / ("before_" + camera + ".png")
            if not path.is_file():
                raise ValueError("Missing causal actual ACK image for fresh worker")
            result["view_images"].append(
                dict(camera=camera, role="previous_actual_ACK_before", path=str(path))
            )
    # Reuse exact pixels only after this recipient/context proved their earlier
    # transport. A fresh recipient or explicit recovery still gets full RGB.
    from .recipient_images import select

    if active.get("causal_anchor_sent") and not delivery_epoch:
        result["view_images"], reused = select(
            root,
            worker_id,
            event.get("context_generation", 0),
            compacted,
            packet.get("episode_id"),
            result["view_images"],
        )
        if reused:
            result["reused_images"] = reused
    atomic(directory / "view.json", result)
    atomic(
        directory / "prepared.json",
        dict(
            **result["worker_binding"],
            view_sha256=sha(directory / "view.json"),
            prepared_at=datetime.now(timezone.utc).isoformat(),
            instruction_after=sorted(delivery.pending or delivery.sent),
            images=[
                dict(path=v["path"], camera=v.get("camera"), sha256=sha(v["path"]))
                for v in result["view_images"]
            ],
            reused_images=result.get("reused_images", []),
        ),
    )
    active["native_compactions"] = compacted
    atomic(active_path, active)
    result["view_sha256"] = sha(directory / "view.json")
    return result


def main(argv=None):
    from .delegated_budget import BudgetAdmissionBlocked
    from .bounded_delivery import DeliveryCapacityExceeded

    try:
        return _main(argv)
    except BudgetAdmissionBlocked as error:
        print(
            json.dumps(
                dict(
                    budget_blocked=True,
                    window_done=True,
                    finished=False,
                    physical_dispatch=False,
                    budget_admission=error.receipt,
                ),
                ensure_ascii=False,
            )
        )
    except StaleReview:
        print(
            json.dumps(
                dict(
                    review_retired=True,
                    window_done=True,
                    physical_dispatch=False,
                    do_not_replay=True,
                )
            )
        )
    except DeliveryCapacityExceeded as error:
        print(json.dumps(error.receipt))


def _main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--action",
        choices=(
            "router-next",
            "router-launch",
            "run-router",
            "coordinator-resume",
            "coordinator-park",
            "coordinator-finish",
            "step",
            "pump",
            "launch-pump",
            "run-pump",
            "collect-pump",
            "recover-evidence",
            "await-next",
            "helper",
            "worker-helper",
            "view",
            "recover-view",
            "page",
            "evidence",
            "evidence-page",
            "decide",
        ),
        required=True,
    )
    parser.add_argument(
        "--metadata-request",
        help="Exact coordinator routing delivery token; never an action retry",
    )
    parser.add_argument("--event")
    parser.add_argument("--worker")
    parser.add_argument("--worker-agent")
    parser.add_argument("--decision-json")
    parser.add_argument("--view-sha256")
    parser.add_argument("--page", type=int)
    parser.add_argument("--recovery-token")
    parser.add_argument("--query-json")
    parser.add_argument("--request-id")
    args = parser.parse_args(argv)
    root = args.run.resolve()
    # Freeze selection is mandatory for every helper/worker entry.
    manifest = read(root / "launch_manifest.json")
    frozen = Path(manifest["framework_source"]).resolve()
    from .source_tree import ensure_source

    ensure_source(frozen, ["delegate", *(argv or sys.argv[2:])])
    if args.action in ("helper", "worker-helper"):
        from .delegate_helper import coordinator_source, worker_source

        if args.action == "worker-helper" and (not args.worker or not args.event):
            parser.error("worker-helper requires --worker and --event")
        if args.action == "worker-helper":
            event = current(root, args.event)
            assignment = read(
                root / "delegation/events" / args.event / "assignment.json"
            )
            if assignment["worker_id"] != args.worker:
                parser.error("Worker helper does not match the current assignment")
            # Register before loading any evidence, so bootstrap failures also
            # remain in the attempt's accounting rather than disappearing.
            register(root, "decision_worker", args.worker)
            if args.recovery_token:
                recovery = read(
                    root / "delegation/events" / args.event / "recovery.json"
                )
                prepared = read(
                    root / "delegation/events" / args.event / "prepared.json"
                )
                if (
                    recovery["token"] != args.recovery_token
                    or recovery["phase"] != "awaiting_refresh"
                    or prepared["thread_id"] != identity()
                    or not prepared.get("recovery_pending")
                ):
                    raise ValueError(
                        "Recovery helper requires the actual current worker and exact pending token"
                    )
        result = dict(
            source=coordinator_source(root)
            if args.action == "helper"
            else worker_source(
                root, args.worker, args.event, recovery_token=args.recovery_token
            )
        )
    elif args.action in (
        "coordinator-resume",
        "coordinator-park",
        "coordinator-finish",
    ):
        from . import coordinator_lifecycle as lifecycle, episode_router

        coordinator(root)
        if args.action == "coordinator-park":
            result = lifecycle.park(root, args.worker, args.event, args.worker_agent)
        elif args.action == "coordinator-finish":
            result = lifecycle.close(root)
        else:
            prior = lifecycle.resume(root)
            result = (
                dict(finished=True, record_path=str(root / "result.json"))
                if prior.get("closed")
                else episode_router.next_metadata(
                    root,
                    prior.get("worker_id"),
                    prior.get("event_id"),
                    request_token=args.metadata_request,
                    request_kind="coordinator-resume",
                )
            )
    elif args.action in ("router-next", "router-launch", "run-router"):
        from . import episode_router

        if args.action == "router-next":
            result = episode_router.next_metadata(
                root, args.worker, args.event, request_token=args.metadata_request
            )
        elif args.action == "router-launch":
            # Compatibility for callers still following the older prompt:
            # the episode router already owns all window launches.
            result = episode_router.launch(root)
        else:
            result = episode_router.run(root)
    elif args.action == "step":
        result = step(root, args.event)
    elif args.action in (
        "pump",
        "launch-pump",
        "run-pump",
        "collect-pump",
        "recover-evidence",
        "await-next",
    ):
        if not args.worker or not args.event:
            parser.error("Window operation requires --worker and --event")
        action = {
            "pump": pump,
            "launch-pump": launch_pump,
            "run-pump": run_pump,
            "collect-pump": collect_pump,
            "recover-evidence": recover_evidence,
            "await-next": await_next,
        }[args.action]
        result = action(root, args.worker, args.event)
        if args.action == "await-next" and result.get("window_done"):
            from .coordinator_lifecycle import callback

            notification = callback(root, args.worker, args.event)
            if notification:
                result["coordinator_callback"] = notification
    elif args.action in ("view", "recover-view"):
        if not args.worker or not args.event:
            parser.error("view requires --worker and --event")
        from .bounded_delivery import prepare

        result = prepare(
            root,
            args.event,
            view(
                root,
                args.worker,
                args.event,
                recovery_token=args.recovery_token
                if args.action == "recover-view"
                else None,
            ),
        )
    elif args.action in ("page", "evidence-page"):
        from .bounded_delivery import page

        result = page(
            root,
            args.event,
            args.page,
            identity(),
            supplement_id=args.request_id if args.action == "evidence-page" else None,
        )
    elif args.action == "evidence":
        current(root, args.event)
        from .bounded_delivery import supplement

        if not args.query_json or not args.view_sha256:
            parser.error("evidence requires a query and exact source view binding")
        from .evidence_api import EvidenceBindingError
        from .bounded_delivery import DeliveryIncomplete, ContextRetired

        try:
            result = supplement(
                root,
                args.worker,
                args.event,
                args.view_sha256,
                json.loads(args.query_json),
            )
        except DeliveryIncomplete as error:
            atomic(
                root / "delegation/events" / args.event / "delivery_incomplete.json",
                dict(
                    event_id=args.event,
                    view_sha256=args.view_sha256,
                    error=str(error),
                    physical_dispatch=False,
                    kind="context_retired"
                    if isinstance(error, ContextRetired)
                    else "public_delivery",
                ),
            )
            result = dict(
                needs_evidence_recovery=True,
                event_id=args.event,
                error=str(error),
                physical_dispatch=False,
            )
        except EvidenceBindingError as error:
            failure = dict(
                error=str(error),
                event_id=args.event,
                worker_id=args.worker,
                replay_allowed=False,
            )
            atomic(
                root
                / "delegation/events"
                / args.event
                / "control_contract_failure.json",
                failure,
            )
            atomic(root / "delegation_failure.json", failure)
            raise
    else:
        if not all((args.worker, args.event, args.decision_json, args.view_sha256)):
            parser.error("decide requires worker, event, view-sha256 and decision-json")
        try:
            result = decide(
                root,
                args.worker,
                args.event,
                json.loads(args.decision_json),
                args.view_sha256,
            )
        except StaleReview:
            result = dict(review_retired=True, event_id=args.event, do_not_replay=True)
        except StaleView:
            result = dict(
                needs_evidence_recovery=True, event_id=args.event, do_not_replay=True
            )
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


def worker_finished(root, event, worker_id):
    """Numeric lifecycle only; a prior final must not finish a current job."""
    root = Path(root)
    directory = root / "delegation/events" / event["event_id"]
    prepared_path = directory / "prepared.json"
    assignment = read(directory / "assignment.json")
    if prepared_path.exists():
        prepared = read(prepared_path)
        thread, after = (
            prepared["thread_id"],
            prepared.get(
                "lifecycle_after", prepared.get("prepared_at", assignment["created_at"])
            ),
        )
    else:
        matches = [
            read(p)
            for p in (root / "delegation/agents").glob("*/actor_binding.json")
            if read(p).get("worker_id") == worker_id
        ]
        if not matches:
            return False
        thread, after = (
            matches[0]["thread_id"],
            assignment.get("lifecycle_after", assignment["created_at"]),
        )
    snapshot = root / "delegation/agents" / thread / "controller_token_usage.json"
    final = read(snapshot).get("actor_finished_at") if snapshot.exists() else None
    return bool(
        final
        and datetime.fromisoformat(final.replace("Z", "+00:00"))
        >= datetime.fromisoformat(after.replace("Z", "+00:00"))
    )


def signal_next(root, event_id, value):
    path = Path(root) / "delegation/events" / event_id / "next.json"
    if path.exists() and read(path) != value:
        raise ValueError("A different next-event signal already exists")
    atomic(path, value)


def await_next(root, worker_id, event_id):
    """Worker-side local wait; no model turn, action or schema judgment."""
    root = Path(root)
    directory = root / "delegation/events" / event_id
    staged = read(directory / "staged.json")
    if staged["worker_id"] != worker_id or staged["worker_thread_id"] != identity():
        raise ValueError(
            "Only the actual staged-decision worker can wait for its successor"
        )
    packet = read(directory / "view.json").get("input", {})
    stage_instance = (packet.get("system05") or {}).get("instance_id")
    while True:
        failure = worker_directory(root, worker_id) / "pump_failure.json"
        if failure.exists():
            return dict(
                window_done=True, finished=False, error=read(failure), event_id=event_id
            )
        pidfile = worker_directory(root, worker_id) / "pump_process.json"
        if (
            pidfile.exists()
            and not process_alive(read(pidfile))
            and not (directory / "next.json").exists()
        ):
            return dict(
                window_done=True,
                finished=False,
                error="Owning window pump disappeared; never replay",
                event_id=event_id,
            )
        from .stage_memory import released

        release = released(
            root,
            worker_id,
            read(root / "events" / event_id / "event.json"),
            stage_instance,
        )
        if release is not None:
            return release
        path = directory / "next.json"
        if path.exists():
            signal = read(path)
            if (
                signal["worker_id"] != worker_id
                or signal["completed_event_id"] != event_id
            ):
                raise ValueError("Wrong successor signal binding")
            return signal
        for name in ("result.json", "failure.json", "operator_cancelled.json"):
            if (root / name).exists():
                return dict(
                    worker_id=worker_id,
                    completed_event_id=event_id,
                    window_done=True,
                    finished=True,
                    record_path=str(root / name),
                )
        time.sleep(0.2)


def pump(root, worker_id, first_event_id):
    """Coordinator-owned deterministic relay for a whole bounded window.

    The model delegates once, then this tool waits/stages/relays sequentially.
    Every review still has a newly completed worker judgment and exact ticket;
    a routing permit is never approval of a subsequent candidate.
    """
    root = Path(root)
    owner = coordinator(root)
    cursor_path = worker_directory(root, worker_id) / "pump_cursor.json"
    with (worker_directory(root, worker_id) / "pump.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A transport recovery can wait behind a still-running older pump.
        # Read only after ownership of the lock, never resume a stale cursor.
        if cursor_path.exists():
            cursor = read(cursor_path)
            if (
                cursor["coordinator_thread_id"] != owner
                or cursor["first_event_id"] != first_event_id
            ):
                raise ValueError(
                    "Window pump belongs to another owner or initial review"
                )
        else:
            cursor = dict(
                coordinator_thread_id=owner,
                first_event_id=first_event_id,
                event_id=first_event_id,
                phase="awaiting_staged",
            )
            atomic(cursor_path, cursor)
        refresh_at = 0
        while True:
            event = read(root / "events" / cursor["event_id"] / "event.json")
            if cursor["phase"] in ("needs_evidence_recovery", "evidence_blocked"):
                return cursor["next_metadata"]
            if cursor["phase"] == "window_done":
                # Repeated calls only wait for the same worker's final and return
                # the already-recorded next metadata; never relay again.
                while not worker_finished(root, event, worker_id):
                    DelegatedUsage(root).refresh()
                    terminal = next(
                        (
                            root / n
                            for n in (
                                "result.json",
                                "failure.json",
                                "operator_cancelled.json",
                            )
                            if (root / n).exists()
                        ),
                        None,
                    )
                    if terminal is not None:
                        return dict(finished=True, record_path=str(terminal))
                    time.sleep(0.5)
                return cursor["next_metadata"]
            assignment = read(
                root / "delegation/events" / event["event_id"] / "assignment.json"
            )
            if (
                assignment["worker_id"] != worker_id
                or assignment["coordinator_thread_id"] != owner
            ):
                raise ValueError("Window routing has no matching coordinator permit")
            staged_path = root / "delegation/events" / event["event_id"] / "staged.json"
            retired = root / "events" / event["event_id"] / "retired.json"
            while not staged_path.exists() and not retired.exists():
                terminal = next(
                    (
                        root / n
                        for n in (
                            "result.json",
                            "failure.json",
                            "operator_cancelled.json",
                        )
                        if (root / n).exists()
                    ),
                    None,
                )
                if terminal is not None:
                    signal_next(
                        root,
                        event["event_id"],
                        dict(
                            worker_id=worker_id,
                            completed_event_id=event["event_id"],
                            window_done=True,
                            finished=True,
                        ),
                    )
                    return dict(finished=True, record_path=str(terminal))
                if time.monotonic() >= refresh_at:
                    DelegatedUsage(root).refresh()
                    refresh_at = time.monotonic() + 2
                    if retired.exists():
                        break  # Actual context retirement is re-routed, never replayed.
                    if (
                        worker_finished(root, event, worker_id)
                        and not (root / "cancel_requested.json").exists()
                    ):
                        folder = root / "delegation/events" / event["event_id"]
                        # A model's inability to locate an evidence interface is
                        # not a failed native action or a host-mapped-field repair.
                        if any(
                            (folder / n).exists()
                            for n in (
                                "decision_attempt.json",
                                "control_contract_failure.json",
                                "relay_intent.json",
                            )
                        ):
                            raise RuntimeError(
                                "Worker ended after a control attempt; no replay"
                            )
                        current(root, event["event_id"])
                        if (
                            Path(event["decision_path"]).exists()
                            or Path(event["delivered_path"]).exists()
                        ):
                            raise RuntimeError(
                                "Uncertain native submission; evidence recovery forbidden"
                            )
                        if not (folder / "prepared.json").exists():
                            from .context_resume import request

                            metadata = request(
                                root, event, worker_id, owner, first_event_id
                            )
                            cursor.update(
                                phase="needs_evidence_recovery", next_metadata=metadata
                            )
                            atomic(cursor_path, cursor)
                            return metadata
                        from .evidence_recovery import classify, blocked

                        classification = classify(
                            root, event, read(folder / "prepared.json")
                        )
                        if (
                            classification["kind"]
                            in ("field_lookup", "history_lookup", "evidence_lookup")
                            and (folder / "lookup_recovery.json").exists()
                        ):
                            from .evidence_recovery import continue_review

                            classification = continue_review(
                                root, event, read(folder / "prepared.json")
                            )
                        if classification["kind"] == "review_continuation":
                            if (folder / "review_continuation.json").exists():
                                raise RuntimeError(
                                    "Worker again ended without a native judgment after complete evidence and explicit lifecycle correction; no action was submitted"
                                )
                        elif classification["kind"] == "blocked" or (
                            classification["kind"] != "helper_restore"
                            and (
                                (folder / "recovery.json").exists()
                                or (folder / "lookup_recovery.json").exists()
                            )
                        ):
                            metadata = blocked(
                                root,
                                event,
                                worker_id,
                                "Read-only evidence recovery exhausted"
                                if classification["kind"] != "blocked"
                                else classification["reason"],
                                classification=classification,
                            )
                            cursor.update(
                                phase="evidence_blocked", next_metadata=metadata
                            )
                            atomic(cursor_path, cursor)
                            return metadata
                        metadata = dict(
                            needs_evidence_recovery=True,
                            finished=False,
                            worker_id=worker_id,
                            event_id=first_event_id,
                            current_event_id=event["event_id"],
                            evidence_recovery=classification,
                            instruction="Keep this scene and exact ticket; recover the same worker once, never create a new judgment or replay an action.",
                        )
                        cursor.update(
                            phase="needs_evidence_recovery", next_metadata=metadata
                        )
                        atomic(cursor_path, cursor)
                        return metadata
                time.sleep(0.2)
            metadata = step(root, event["event_id"])
            again = (
                not metadata["finished"]
                and metadata["worker_id"] == worker_id
                and metadata["reuse_worker"]
            )
            signal = dict(
                worker_id=worker_id,
                completed_event_id=event["event_id"],
                window_done=not again,
                finished=metadata["finished"],
            )
            if again:
                signal["next_event_id"] = metadata["event_id"]
            signal_next(root, event["event_id"], signal)
            if again:
                cursor["event_id"] = metadata["event_id"]
                atomic(cursor_path, cursor)
            else:
                cursor.update(phase="window_done", next_metadata=metadata)
                atomic(cursor_path, cursor)


def process_alive(record):
    try:
        stat = Path("/proc") / str(record["pid"]) / "stat"
        # Start time prevents accepting an unrelated reused PID.
        fields = stat.read_text().rsplit(")", 1)[1].split()
        return fields[0] != "Z" and fields[19] == record["start_ticks"]
    except (OSError, KeyError, IndexError):
        return False


def launch_pump(root, worker_id, first_event_id):
    import subprocess

    root = Path(root)
    owner = coordinator(root)
    directory = worker_directory(root, worker_id)
    with (directory / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "pump_process.json"
        if path.exists():
            record = read(path)
            if (record["owner"], record["event_id"]) != (owner, first_event_id):
                raise ValueError("Existing pump has a different owner/ticket")
            if (directory / "pump_result.json").exists() or process_alive(record):
                return dict(
                    wait_for_worker_final=True,
                    worker_id=worker_id,
                    event_id=first_event_id,
                )
            raise RuntimeError("Prior pump died; fail the attempt rather than replay")
        command = [
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
            "delegate",
            "--action",
            "run-pump",
            "--run",
            str(root),
            "--worker",
            worker_id,
            "--event",
            first_event_id,
        ]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        with (directory / "pump.log").open("ab") as log:
            process = subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        fields = (
            (Path("/proc") / str(process.pid) / "stat")
            .read_text()
            .rsplit(")", 1)[1]
            .split()
        )
        atomic(
            path,
            dict(
                pid=process.pid,
                start_ticks=fields[19],
                owner=owner,
                event_id=first_event_id,
            ),
        )
    return dict(
        wait_for_worker_final=True, worker_id=worker_id, event_id=first_event_id
    )


def run_pump(root, worker_id, first_event_id):
    root = Path(root)
    directory = worker_directory(root, worker_id)
    try:
        result = pump(root, worker_id, first_event_id)
    except BaseException as error:
        from .delegated_budget import BudgetAdmissionBlocked

        if isinstance(error, BudgetAdmissionBlocked):
            result = dict(
                budget_blocked=True, finished=False, budget_admission=error.receipt
            )
            cursor = directory / "pump_cursor.json"
            if cursor.exists():
                event_id = read(cursor)["event_id"]
                path = root / "delegation/events" / event_id / "next.json"
                if not path.exists():
                    signal_next(
                        root,
                        event_id,
                        dict(
                            worker_id=worker_id,
                            completed_event_id=event_id,
                            window_done=True,
                            finished=False,
                            budget_blocked=True,
                        ),
                    )
            atomic(directory / "pump_result.json", result)
            return dict(record_path=str(directory / "pump_result.json"))
        failure = dict(
            error_type=type(error).__name__,
            error=str(error),
            worker_id=worker_id,
            event_id=first_event_id,
            replay_allowed=False,
        )
        atomic(directory / "pump_failure.json", failure)
        result = dict(error=failure, finished=False)
        # Native owning host terminates a contract failure; actor never repairs it.
        atomic(root / "delegation_failure.json", failure)
    atomic(directory / "pump_result.json", result)
    return dict(record_path=str(directory / "pump_result.json"))


def collect_pump(root, worker_id, first_event_id):
    root = Path(root)
    owner = coordinator(root)
    directory = worker_directory(root, worker_id)
    record = read(directory / "pump_process.json")
    if (record["owner"], record["event_id"]) != (owner, first_event_id):
        raise ValueError("Cannot collect another owner/window result")
    while not (directory / "pump_result.json").exists():
        if not process_alive(record):
            return dict(
                error="Window pump died without result; no replay", finished=False
            )
        time.sleep(0.1)
    return read(directory / "pump_result.json")


def recover_evidence(root, worker_id, first_event_id):
    """One confirmed-unsubmitted recovery, with no scene or candidate reset."""
    import secrets
    import shutil

    root = Path(root)
    owner = coordinator(root)
    directory = worker_directory(root, worker_id)
    with (directory / "launch.lock").open("a") as launch_lock:
        fcntl.flock(launch_lock, fcntl.LOCK_EX)
        cursor = read(directory / "pump_cursor.json")
        if (
            cursor["coordinator_thread_id"],
            cursor["first_event_id"],
            cursor["phase"],
        ) != (owner, first_event_id, "needs_evidence_recovery"):
            raise ValueError("No matching confirmed evidence recovery request")
        event_id = cursor["event_id"]
        retired = root / "events" / event_id / "retired.json"
        if retired.exists():
            from .evidence_recovery import reroute_retired

            folder = root / "delegation/events" / event_id
            with (folder / "decision.lock").open("a") as decision_lock:
                fcntl.flock(decision_lock, fcntl.LOCK_EX)
                return reroute_retired(root, worker_id, first_event_id, owner, cursor)
        event = current(root, event_id)
        folder = root / "delegation/events" / event_id
        with (folder / "decision.lock").open("a") as decision_lock:
            fcntl.flock(decision_lock, fcntl.LOCK_EX)
            if any(
                (root / n).exists()
                for n in (
                    "result.json",
                    "failure.json",
                    "operator_cancelled.json",
                    "delegation_failure.json",
                    "cancel_requested.json",
                )
            ):
                raise ValueError("A terminal/cancelled host cannot be recovered")
            forbidden = (
                "staged.json",
                "decision_attempt.json",
                "relay_intent.json",
                "control_contract_failure.json",
            )
            if (
                any((folder / n).exists() for n in forbidden)
                or Path(event["decision_path"]).exists()
                or Path(event["delivered_path"]).exists()
            ):
                raise ValueError(
                    "Recovery requires no prior submission and no prior recovery; never replay"
                )
            assignment = read(folder / "assignment.json")
            if (assignment["worker_id"], assignment["coordinator_thread_id"]) != (
                worker_id,
                owner,
            ):
                raise ValueError("Recovery has a different owner or worker")
            result = read(directory / "pump_result.json")
            if not result.get("needs_evidence_recovery"):
                raise ValueError("The prior pump did not request evidence recovery")
            process = read(directory / "pump_process.json")
            if (process["owner"], process["event_id"]) != (owner, first_event_id):
                raise ValueError("Pump process belongs to a different owner/window")
            if (folder / "context_resume_pending.json").exists():
                from .context_resume import resume

                return resume(
                    root, event, worker_id, owner, first_event_id, cursor, process
                )
            prepared = read(folder / "prepared.json")
            active = read(root / "delegation/active_worker.json")
            if (
                prepared["worker_id"] != worker_id
                or prepared["event_id"] != event_id
                or active["worker_id"] != worker_id
                or prepared["thread_id"] != active.get("thread_id")
                or prepared["view_sha256"] != sha(folder / "view.json")
                or prepared["input_sha256"] != event["input_sha256"]
            ):
                raise ValueError(
                    "Actual worker/prepared evidence binding changed; recovery is forbidden"
                )
            deadline = time.monotonic() + 10
            while process_alive(process):
                if time.monotonic() > deadline:
                    raise ValueError(
                        "Old pump is still live; cannot begin a second window owner"
                    )
                time.sleep(0.05)
            # Waiting for process exit is a transaction boundary: cancellation,
            # native retirement or immutable-file corruption may have happened.
            if any(
                (root / n).exists()
                for n in (
                    "result.json",
                    "failure.json",
                    "operator_cancelled.json",
                    "delegation_failure.json",
                    "cancel_requested.json",
                )
            ):
                raise ValueError("Host terminated or cancelled during recovery wait")
            if current(root, event_id) != event:
                raise ValueError("Native ticket changed during recovery wait")
            if (
                read(directory / "pump_process.json") != process
                or read(directory / "pump_cursor.json") != cursor
            ):
                raise ValueError("Owning pump/cursor changed during recovery wait")
            from .contract_view import digest

            receipt = read(root / "events" / event_id / "presentation_receipt.json")
            if receipt["native_input_sha256"] != event["input_sha256"] or receipt[
                "native_schema_sha256"
            ] != digest(read(event["schema_path"])):
                raise ValueError(
                    "Native schema/input receipt changed; recovery cannot repair it"
                )
            assignment = read(folder / "assignment.json")
            prepared = read(folder / "prepared.json")
            active = read(root / "delegation/active_worker.json")
            if (
                assignment["worker_id"] != worker_id
                or assignment["coordinator_thread_id"] != owner
                or prepared["worker_id"] != worker_id
                or prepared["event_id"] != event_id
                or active["worker_id"] != worker_id
                or prepared["thread_id"] != active.get("thread_id")
                or prepared["view_sha256"] != sha(folder / "view.json")
                or prepared["input_sha256"] != event["input_sha256"]
            ):
                raise ValueError(
                    "Prepared worker/input binding changed during recovery wait"
                )
            from .delegated_budget import require_admission

            require_admission(root, "recover_evidence", role="decision_worker")
            from .evidence_recovery import classify, blocked

            classification = classify(root, event, prepared)
            if (folder / "review_continuation.json").exists() and classification[
                "kind"
            ] != "helper_restore":
                raise ValueError(
                    "No repeated judgment continuation; only a proved new helper binding loss can reload"
                )
            if (
                classification["kind"]
                in ("field_lookup", "history_lookup", "evidence_lookup")
                and (folder / "lookup_recovery.json").exists()
            ):
                from .evidence_recovery import continue_review

                classification = continue_review(root, event, prepared)
            if classification["kind"] == "blocked":
                return blocked(root, event, worker_id, classification["reason"])
            if classification["kind"] not in (
                "review_continuation",
                "helper_restore",
            ) and any(
                (folder / n).exists() for n in ("recovery.json", "lookup_recovery.json")
            ):
                raise ValueError(
                    "No repeated evidence refresh or lookup; finish the original review"
                )
            token = secrets.token_hex(16)
            if classification["kind"] == "review_continuation":
                continuation = dict(
                    event_id=event_id,
                    worker_id=worker_id,
                    worker_thread_id=prepared["thread_id"],
                    view_sha256=prepared["view_sha256"],
                    input_sha256=event["input_sha256"],
                    requested_at=datetime.now(timezone.utc).isoformat(),
                    physical_dispatch=False,
                    control_assessment_supplied=False,
                )
                atomic(folder / "review_continuation.json", continuation)
                prepared["lifecycle_after"] = continuation["requested_at"]
                atomic(folder / "prepared.json", prepared)
                archive = directory / "pump_rounds" / token
                archive.mkdir(parents=True)
                for name in ("pump_process.json", "pump_result.json"):
                    shutil.move(str(directory / name), str(archive / name))
                cursor.pop("next_metadata", None)
                cursor["phase"] = "awaiting_staged"
                atomic(directory / "pump_cursor.json", cursor)
                task = (
                    "Resume the same unsubmitted judgment: complete current text, images and supplements were delivered. Visual uncertainty is not a delivery fault "
                    "and cannot justify final or suspension. Preserve the original view/helper/candidate/conversation/scene/NOTES without rereading the full packet. "
                    "Keep uncertainty in the assessment offered for this decision and judge the current candidate. "
                    "An aligned candidate may receive a shorter prefix. Local edit/EEF still requires observed execution failure or misaligned next intent; "
                    "an observation correction requires an explicit observation purpose. Never turn uncertainty into claimed success, failure, another press or a takeover reason. "
                    "Call only the stored helper(complete_decision); never replay an old judgment. The host does not choose your action or conclusion."
                )
                return dict(
                    worker_id=worker_id,
                    event_id=first_event_id,
                    current_event_id=event_id,
                    followup_task=task,
                    physical_dispatch=False,
                    same_view=True,
                    recovery_kind="review_continuation",
                )
            if classification["kind"] in (
                "field_lookup",
                "history_lookup",
                "evidence_lookup",
            ):
                lookup = dict(
                    event_id=event_id,
                    worker_id=worker_id,
                    worker_thread_id=prepared["thread_id"],
                    view_sha256=prepared["view_sha256"],
                    input_sha256=event["input_sha256"],
                    query=classification["query"],
                    requested_at=datetime.now(timezone.utc).isoformat(),
                    physical_dispatch=False,
                )
                atomic(folder / "lookup_recovery.json", lookup)
                # Keep prepared_at for the already-proved main transport. Only
                # lifecycle changes; the same exact ready view remains usable.
                prepared["lifecycle_after"] = lookup["requested_at"]
                atomic(folder / "prepared.json", prepared)
                archive = directory / "pump_rounds" / token
                archive.mkdir(parents=True)
                for name in ("pump_process.json", "pump_result.json"):
                    shutil.move(str(directory / name), str(archive / name))
                cursor.pop("next_metadata", None)
                cursor["phase"] = "awaiting_staged"
                atomic(directory / "pump_cursor.json", cursor)
                task = (
                    "The current view remains unsubmitted and completely bound. Keep the same candidate, conversation, scene and public delivery proof. "
                    "This is a targeted read-only lookup, not a refresh or full-packet reread. Set max_output_tokens:32000 on the same functions.exec first "
                    'and call only await eval(load("worker_helper"))(null,'
                    + json.dumps(classification["query"], ensure_ascii=False)
                    + "). "
                    "For fields, not_applicable means inapplicable, not lost evidence. Finish the original schema judgment after receiving the result. "
                    "Visual uncertainty is not missing: preserve uncertainty in the offered assessment and finish the judgment on this view. "
                    "Do not final or suspend because visibility is poor, or invent success/failure or another press. "
                    "Report a specific defect only for an actual tool-delivery fault."
                )
                return dict(
                    worker_id=worker_id,
                    event_id=first_event_id,
                    current_event_id=event_id,
                    followup_task=task,
                    physical_dispatch=False,
                    same_view=True,
                    recovery_kind=classification["kind"],
                )
            recovery = dict(
                event_id=event_id,
                worker_id=worker_id,
                coordinator_thread_id=owner,
                input_sha256=event["input_sha256"],
                token=token,
                phase="awaiting_refresh",
                prior_view_sha256=prepared["view_sha256"],
                worker_thread_id=prepared["thread_id"],
                requested_at=datetime.now(timezone.utc).isoformat(),
                physical_dispatch=False,
            )
            if classification["kind"] == "helper_restore":
                recovery["tool_binding_error"] = classification["proof"]
                prior = folder / "recovery.json"
                if prior.exists():
                    archive = folder / "helper_binding_rounds" / token
                    archive.mkdir(parents=True)
                    shutil.copy2(prior, archive / "recovery.json")
            atomic(folder / "recovery.json", recovery)
            prepared = read(folder / "prepared.json")
            prepared.update(
                recovery_pending=True,
                prepared_at=recovery["requested_at"],
                lifecycle_after=recovery["requested_at"],
            )
            atomic(folder / "prepared.json", prepared)
            archive = directory / "pump_rounds" / token
            archive.mkdir(parents=True)
            for name in ("pump_process.json", "pump_result.json"):
                shutil.move(str(directory / name), str(archive / name))
            cursor.pop("next_metadata", None)
            cursor["phase"] = "awaiting_staged"
            atomic(directory / "pump_cursor.json", cursor)
    command = shlex.join(
        [
            "env",
            "PYTHONPATH=" + str(Path(__file__).resolve().parents[2]),
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
            "delegate",
            "--action",
            "worker-helper",
            "--run",
            str(root),
            "--worker",
            worker_id,
            "--event",
            event_id,
            "--recovery-token",
            token,
        ]
    )
    task = (
        "The host confirmed no staged decision, submission or execution for this event. Preserve the same scene, candidate, owner and NOTES; one read-only evidence recovery is authorized. "
        "Do not replay an old decision or output only error/final. Set max_output_tokens:32000 on the first line of the same functions.exec, "
        'run the final command with max_output_tokens:8000 to obtain JSON.source, replace store("worker_helper",source), then immediately eval(source)(). '
        "This refreshes the complete current view and fixed evidence interface. For ACK history use only the helper history query with actual integer ACKs and camera. "
        'Find the interface through helper(null,{kind:"instructions",section:"history"}); do not guess PATH or strip files or repair host-mapped fields. '
        "After receiving evidence, finish the original schema judgment and continue the same window; still report genuinely unrecoverable protocol errors.\n"
        + command
    )
    return dict(
        worker_id=worker_id,
        event_id=first_event_id,
        current_event_id=event_id,
        followup_task=task,
        physical_dispatch=False,
    )


def decide(root, worker_id, event_id, decision, view_sha256):
    root = Path(root)
    current(root, event_id)
    folder = root / "delegation/events" / event_id
    with (folder / "decision.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepared = read(folder / "prepared.json")
        if prepared.get("recovery_pending") or prepared["view_sha256"] != view_sha256:
            raise StaleView(
                "This delivery was retired before submission; no action was dispatched by this call"
            )
        try:
            return _decide(root, worker_id, event_id, decision, view_sha256)
        except (StaleReview, StaleView):
            raise
        except Exception as error:
            from .bounded_delivery import DeliveryIncomplete, ContextRetired

            if isinstance(error, DeliveryIncomplete):
                atomic(
                    folder / "delivery_incomplete.json",
                    dict(
                        event_id=event_id,
                        view_sha256=view_sha256,
                        error=str(error),
                        physical_dispatch=False,
                        kind="context_retired"
                        if isinstance(error, ContextRetired)
                        else "public_delivery",
                    ),
                )
                return dict(
                    needs_evidence_recovery=True,
                    event_id=event_id,
                    error=str(error),
                    physical_dispatch=False,
                )
            failure = dict(
                error_type=type(error).__name__,
                error=str(error),
                event_id=event_id,
                worker_id=worker_id,
                replay_allowed=False,
            )
            atomic(folder / "control_contract_failure.json", failure)
            atomic(root / "delegation_failure.json", failure)
            raise


def _decide(root, worker_id, event_id, decision, view_sha256):
    root = Path(root)
    event = current(root, event_id)
    directory = root / "delegation/events" / event_id
    prepared = read(directory / "prepared.json")
    if (prepared["worker_id"], prepared["thread_id"], prepared["view_sha256"]) != (
        worker_id,
        identity(),
        view_sha256,
    ):
        raise ValueError(
            "Decision does not acknowledge this worker exact delivered view"
        )
    DelegatedUsage(root).refresh()
    current(root, event_id)  # Usage refresh may retire the old native context.
    own = read(root / "delegation/agents" / identity() / "controller_token_usage.json")
    if own.get("context_compaction_generation", 0) != prepared["native_compactions"]:
        from .bounded_delivery import ContextRetired

        raise ContextRetired(
            "Worker context compacted; fetch and judge the full view again before staging"
        )
    from .bounded_delivery import verify

    public_delivery = verify(root, event_id, prepared)
    if not isinstance(decision, dict):
        raise ValueError("A completed worker judgment must be a JSON object")
    # The native loop owns schema rejection and unchanged-ticket
    # correction. Rejecting actor-authored fields here would turn that original
    # recoverable judgment error into a fatal host/transport failure.
    atomic(
        directory / "decision_attempt.json",
        dict(
            event_id=event_id,
            view_sha256=view_sha256,
            worker_thread_id=identity(),
            decision_sha256=hashlib.sha256(
                json.dumps(decision, sort_keys=True, allow_nan=False).encode()
            ).hexdigest(),
        ),
    )
    record = dict(
        event_id=event_id,
        input_sha256=event["input_sha256"],
        worker_id=worker_id,
        worker_thread_id=identity(),
        view_sha256=view_sha256,
        decision=decision,
        image_delivery=prepared["images"],
        public_delivery=public_delivery,
        acknowledged_after_successful_prior_text_and_image_delivery=True,
    )
    staged = directory / "staged.json"
    if staged.exists() and read(staged) != record:
        raise ValueError(
            "A different decision is already staged; never overwrite uncertain work"
        )
    atomic(staged, record)
    return dict(event_id=event_id, decision_path=str(staged), physical_dispatch=False)


def validate_relay(root, event):
    directory = Path(root) / "delegation/events" / event["event_id"]
    staged, prepared = (
        read(directory / "staged.json"),
        read(directory / "prepared.json"),
    )
    assignment = read(directory / "assignment.json")
    if (
        staged["event_id"] != event["event_id"]
        or staged["input_sha256"] != event["input_sha256"]
        or staged["worker_id"] != assignment["worker_id"]
        or staged["worker_thread_id"] != prepared["thread_id"]
        or staged["view_sha256"] != prepared["view_sha256"]
        or sha(directory / "view.json") != prepared["view_sha256"]
    ):
        raise ValueError("Staged decision/evidence/recipient binding changed")
    attempt_path = directory / "decision_attempt.json"
    # The public view proves the evidence the worker received. Independently
    # bind the exact completed judgment to the durable pre-staging commitment;
    # another schema-valid decision is not an interchangeable approval.
    if prepared.get("transport_protocol") or attempt_path.exists():
        if not attempt_path.is_file():
            raise ValueError(
                "Actual worker delivery has no completed decision commitment"
            )
        attempt = read(attempt_path)
        decision_sha = hashlib.sha256(
            json.dumps(staged["decision"], sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if (
            attempt.get("event_id") != event["event_id"]
            or attempt.get("view_sha256") != prepared["view_sha256"]
            or attempt.get("worker_thread_id") != staged["worker_thread_id"]
            or attempt.get("decision_sha256") != decision_sha
        ):
            raise ValueError(
                "Staged judgment differs from the exact completed worker decision"
            )
    if prepared.get("transport_protocol"):
        owner = read(Path(root) / "actor_binding.json")
        if (
            assignment.get("event_id") != event["event_id"]
            or assignment.get("input_sha256") != event["input_sha256"]
            or assignment.get("coordinator_thread_id") != owner.get("thread_id")
            or prepared.get("event_id") != event["event_id"]
            or prepared.get("worker_id") != staged["worker_id"]
            or prepared.get("input_sha256") != event["input_sha256"]
        ):
            raise ValueError(
                "Actual relay owner or immutable native ticket binding changed"
            )
    if prepared.get("transport_protocol"):
        from .bounded_delivery import verify

        if staged.get("public_delivery") != verify(root, event["event_id"], prepared):
            raise ValueError("Actual public delivery proof changed before relay")
    if any(sha(item["path"]) != item["sha256"] for item in prepared["images"]):
        raise ValueError("Delivered worker image bytes changed")
    return staged


def relay(root, event):
    root = Path(root)
    directory = root / "delegation/events" / event["event_id"]
    with (root / "delegation/relay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        staged = validate_relay(root, event)
        wrapped = dict(decision=staged["decision"])
        native = Path(event["decision_path"])
        receipt = dict(
            event_id=event["event_id"],
            input_sha256=event["input_sha256"],
            acknowledged_after_successful_prior_text_and_image_delivery=True,
            evidence_recipient_thread_id=staged["worker_thread_id"],
            worker_id=staged["worker_id"],
            coordinator_thread_id=identity(),
            staged_sha256=sha(directory / "staged.json"),
        )
        # A repeated coordinator command verifies the prior submission, then
        # waits beyond it. It never dispatches an action a second time.
        if native.exists():
            if read(native) != wrapped:
                raise ValueError(
                    "Existing native decision differs; replay is forbidden"
                )
            if (
                not Path(event["delivered_path"]).exists()
                or read(event["delivered_path"]) != receipt
            ):
                raise ValueError(
                    "Uncertain native delivery has no matching receipt; no replay"
                )
            if (directory / "relayed.json").exists():
                return
        else:
            current(root, event["event_id"])
            # Publish the exact completed judgment. Native validate_shape and
            # DecisionTicket.bind remain the sole action/schema authority.
        atomic(directory / "relay_intent.json", receipt)
        if not native.exists():
            atomic(event["delivered_path"], receipt)
            atomic(native, wrapped)
        active_path = root / "delegation/active_worker.json"
        active = read(active_path)
        if active["worker_id"] != staged["worker_id"]:
            raise ValueError("Worker changed before relay bookkeeping completed")
        accepted = active.setdefault("accepted_event_ids", [])
        if event["event_id"] not in accepted:
            accepted.append(event["event_id"])
            active["reviews"] += 1
        active["instruction_sent"] = read(directory / "prepared.json")[
            "instruction_after"
        ]
        active["memory_through"] = event["step_id"]
        active["causal_anchor_sent"] = True
        atomic(active_path, active)
        atomic(directory / "relayed.json", receipt)
        present(root, dict(finished=True), recipient=staged["worker_id"])
        DelegatedUsage(root).refresh()


class DelegatedChannel(LocalChannel):
    def _cancel(self):
        failure = self.root / "delegation_failure.json"
        if failure.exists():
            raise RuntimeError(
                "Owning delegated pump failed: " + read(failure)["error"]
            )
        if (self.root / "contract_failure.json").exists():
            return super()._cancel()
        budget = self.root / "delegation/budget_admission_stop.json"
        if budget.exists():
            from .delegated_budget import BudgetAdmissionBlocked

            raise BudgetAdmissionBlocked(read(budget))
        blocked = self.root / "delegation/evidence_blocked.json"
        if blocked.exists() and not any(
            (self.root / n).exists()
            for n in ("cancel_requested.json", "contract_failure.json")
        ):
            record = read(blocked)
            event = current(self.root, record["current_event_id"])
            if (
                event["request_id"] != record["request_id"]
                or event["input_sha256"] != record["input_sha256"]
                or Path(event["decision_path"]).exists()
                or Path(event["delivered_path"]).exists()
            ):
                raise RuntimeError(
                    "Blocked evidence ticket changed or was submitted; never replay"
                )
            return  # Explicit blocked evidence is not native failure or completion.
        return super()._cancel()

    def _refresh_usage(self):
        failure = self.root / "delegation_failure.json"
        if failure.exists():
            raise RuntimeError(
                "Owning delegated pump failed: " + read(failure)["error"]
            )
        if self.pending:
            folder, event, _ = self.pending
            if (folder / "delivered.json").exists():
                staged = validate_relay(self.root, event)
                receipt = read(folder / "delivered.json")
                if (
                    receipt.get("evidence_recipient_thread_id")
                    != staged["worker_thread_id"]
                ):
                    raise RuntimeError(
                        "Native delivery receipt omits the actual decision worker"
                    )
        return super()._refresh_usage()
