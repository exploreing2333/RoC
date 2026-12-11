"""Read-only evidence integration against the real protected ACK reader."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from event_trigger.launcher import evidence_api as api
from event_trigger.launcher.contract_view import decode_contract, digest, expanded
from event_trigger.paths import PROJECT_ROOT


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def pending(tmp_path, monkeypatch):
    root = tmp_path / "run"
    event_id, worker, thread = "local-0099", "worker-0020", "actual-worker-thread"
    native = root / "events" / event_id
    folder = root / "delegation/events" / event_id
    packet = dict(
        episode_id="this-episode",
        step_id=1959,
        owner="system0",
        system05=dict(stage_index=8),
        skill_route=dict(skill="robot-grasp-mix"),
    )
    source = write(native / "input.json", packet)
    assessment = dict(
        type="object",
        properties=dict(
            outcome=dict(type="string", enum=["uncertain", "observed"]),
            reason=dict(
                type="string",
                minLength=1,
                description="An evidenced public judgment. " * 8,
            ),
        ),
        required=["outcome", "reason"],
        additionalProperties=False,
    )
    branch = dict(
        type="object",
        properties=dict(
            mode=dict(type="string", enum=["approve"]),
            prefix=dict(type="integer", minimum=1, maximum=32),
            assessment=assessment,
        ),
        required=["mode", "prefix", "assessment"],
        additionalProperties=False,
    )
    schema = dict(
        type="object",
        properties=dict(decision=dict(anyOf=[branch])),
        required=["decision"],
        additionalProperties=False,
    )
    schema_path = write(native / "schema.json", schema)
    event = dict(
        event_id=event_id,
        index=99,
        request_id="current-request",
        step_id=1959,
        input_path=str(source),
        schema_path=str(schema_path),
        input_sha256=sha(source),
        decision_path=str(native / "decision.json"),
        context_generation=0,
    )
    write(native / "event.json", event)
    write(root / "current_event.json", event)
    assignment = dict(
        event_id=event_id, worker_id=worker, input_sha256=event["input_sha256"]
    )
    write(folder / "assignment.json", assignment)
    view = write(
        folder / "view.json", dict(input=packet, standing_context={}, types_added={})
    )
    prepared = dict(
        event_id=event_id,
        worker_id=worker,
        thread_id=thread,
        input_sha256=event["input_sha256"],
        view_sha256=sha(view),
        native_compactions=0,
    )
    write(folder / "prepared.json", prepared)
    write(
        root / "delegation/agents" / thread / "actor_binding.json",
        dict(thread_id=thread, worker_id=worker, role="decision_worker"),
    )
    write(
        root / "delegation/agents" / thread / "controller_token_usage.json",
        dict(context_compaction_generation=0),
    )
    write(
        root / "delegation/active_worker.json", dict(thread_id=thread, worker_id=worker)
    )
    write(
        native / "presentation_receipt.json",
        dict(
            native_input_sha256=event["input_sha256"],
            native_schema_sha256=digest(schema),
        ),
    )
    context = root / "episode/agent/context"
    context.mkdir(parents=True)
    shutil.copyfile(
        PROJECT_ROOT / "skills/hybrid-policy/context/read_evidence.py",
        context / "read_evidence.py",
    )
    rows = []
    for step in (1951, 1952, 1959):
        images = []
        for n, camera in enumerate(api.CAMERAS):
            path = (
                root
                / "episode/rollout/experience/transitions"
                / f"step_{step:06d}"
                / (camera + ".png")
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (12, 10), (step % 255, n * 50, 20)).save(path)
            images.append(dict(camera=camera, path=str(path)))
        rows.append(
            dict(
                before_step_id=step - 1,
                after_step_id=step,
                source="system0",
                executed_action=list(range(14)),
                before_eef=dict(left=[1, 2, 3], right=[4, 5, 6]),
                after_eef=dict(left=[2, 3, 4], right=[5, 6, 7]),
                after_images=images,
                forbidden_object_fact="must never leak",
            )
        )
    manifest = write(
        root / "episode/rollout/experience/manifest.json",
        dict(episode_id="this-episode", transitions=rows),
    )
    write(
        root / "episode/rollout/latest.json",
        dict(episode_id="this-episode", step_id=1959),
    )
    write(root / "queue.json", dict(commands=["unchanged"]))
    (root / "NOTES").write_text("Executed receipts only.\n")
    monkeypatch.setenv("CODEX_THREAD_ID", thread)

    def call(request):
        return api.query(root, worker, event_id, prepared["view_sha256"], request)

    return SimpleNamespace(
        root=root,
        folder=folder,
        native=native,
        event=event,
        worker=worker,
        thread=thread,
        prepared=prepared,
        schema=schema,
        manifest=manifest,
        rows=rows,
        call=call,
    )


def snapshot(root):
    # Generated read-only evidence artifacts are the sole permitted writes.
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file() and "/evidence/" not in str(p)
    }


def history(**fields):
    return dict(kind="history", steps=[1952], camera="cam_left_wrist", **fields)


def test_advertised_stage_record_reads_full_prior_details_without_future_or_other_episode_data(
    pending,
):
    from event_trigger.launcher.stage_memory import publish

    p = pending
    record = dict(
        at_step=1900,
        advance=True,
        next_text="Next goal",
        completed_subtasks=["Earlier goal"],
        evidence=dict(
            instance_id="s0_idx0",
            entire_subtask_complete=True,
            requirements=[
                dict(description="Full earlier accepted evidence", satisfied=True)
            ],
        ),
    )
    write(p.root / "episode/rollout/semantic_patches.json", [record])
    card = publish(p.root)[0]
    result = p.call(dict(kind="record", record_id=card["record_id"]))
    assert result["evidence"]["status"] == "ok"
    assert result["data"]["record"]["actor_verified_requirements"] == [
        "Full earlier accepted evidence"
    ]
    assert not (p.native / "decision.json").exists()
    record["at_step"] = 1960
    write(p.root / "episode/rollout/semantic_patches.json", [record])
    publish(p.root)
    assert (
        p.call(dict(kind="record", record_id=card["record_id"]))["evidence"]["error"][
            "code"
        ]
        == "future_or_invalid_record"
    )


def test_actual_ack1952_strip_fixed_argv_and_no_native_mutation(pending, monkeypatch):
    original, calls = api.subprocess.run, []

    def spy(argv, **kwargs):
        calls.append((argv, kwargs))
        return original(argv, **kwargs)

    monkeypatch.setattr(api.subprocess, "run", spy)
    before = snapshot(pending.root)
    result = pending.call(history(arm="left"))
    assert result["evidence"]["status"] == "ok"
    assert result["evidence"]["read_only"] and result["evidence"]["context_preserved"]
    argv, options = calls[0]
    assert argv[:4] == [
        sys.executable,
        str(pending.root / "episode/agent/context/read_evidence.py"),
        str(pending.manifest),
        "--batch",
    ]
    batch = json.loads(argv[4])
    assert batch[0]["steps"] == [1952] and batch[0]["arm"] == "left"
    assert (
        options["cwd"]
        == pending.root / "delegation/workers/worker-0020/evidence/context_0_0"
    )
    assert "shell" not in options and options["stdin"] == subprocess.DEVNULL
    assert len(result["view_images"]) == 1
    image = Path(result["view_images"][0]["path"])
    assert image.is_file() and result["view_images"][0]["sha256"] == sha(image)
    with Image.open(image) as strip:
        assert strip.width == 12 and strip.height > 10
    actual = result["data"]["selections"][0]
    assert actual["reader"]["actual_frames"] == [{"ack": 1952}]
    assert actual["acknowledged_operations"][0]["executed_action"] == list(range(7))
    assert actual["acknowledged_operations"][0]["after_eef"] == {"left": [2, 3, 4]}
    assert "forbidden_object_fact" not in json.dumps(result)
    assert snapshot(pending.root) == before
    assert not (pending.folder / "staged.json").exists()
    assert not (pending.native / "decision.json").exists()


def test_batch_real_reader_deduplicates_and_supports_crop_scale(pending):
    selection = dict(steps=[1952], camera="cam_left_wrist", crop=[0, 0, 6, 8], scale=2)
    result = pending.call(
        dict(
            kind="history",
            queries=[selection, selection, dict(steps=[1951, 1952], camera="cam_high")],
        )
    )
    assert result["evidence"]["status"] == "ok"
    assert [s["status"] for s in result["data"]["selections"]] == ["ok", "reuse", "ok"]
    assert result["data"]["selections"][1]["reader"] == {"reuse_batch_result": 0}
    assert len(result["view_images"]) == 2
    assert Image.open(result["view_images"][0]["path"]).width == 12


def test_current_and_previously_delivered_none_reuse_never_guess_path(pending):
    current = pending.call(dict(kind="history", steps=[1959], camera="cam_left_wrist"))
    assert current["evidence"]["status"] == "reuse" and current["view_images"] == []
    assert current["data"]["selections"][0]["reader"]["image_path"] is None
    first = pending.call(
        history(arm=None)
    )  # Null optional arm never becomes CLI '--arm None'.
    assert first["evidence"]["status"] == "ok"
    directory = Path(first["evidence"]["recipient_evidence_directory"])
    source = Path(pending.rows[1]["after_images"][1]["path"])
    write(
        directory / "context/image_receipts.json",
        dict(
            episode_id="this-episode",
            generation=0,
            images=[["cam_left_wrist", sha(source)]],
        ),
    )
    result = pending.call(history(arm=None))
    assert result["evidence"]["status"] == "reuse" and result["view_images"] == []
    assert Path(
        first["view_images"][0]["path"]
    ).exists()  # Existing old strip is not guessed/re-viewed.


@pytest.mark.parametrize(
    "query_request,code",
    [
        (dict(kind="history", steps=[0], camera="cam_high"), "invalid_ack"),
        (dict(kind="history", steps=[True], camera="cam_high"), "invalid_ack"),
        (dict(kind="history", steps=[1952, 1952], camera="cam_high"), "invalid_ack"),
        (
            dict(kind="history", steps=list(range(1, 8)), camera="cam_high"),
            "ack_not_recorded",
        ),
        (dict(kind="history", steps=[1960], camera="cam_high"), "future_ack"),
        (dict(kind="history", steps=[1952], camera="depth"), "invalid_camera_or_arm"),
        (history(arm="other"), "invalid_camera_or_arm"),
        (history(crop=[0, 0, 0, 1]), "invalid_crop"),
        (history(scale=True), "invalid_scale"),
        (history(path="/other/episode"), "invalid_request"),
        (dict(kind="history", queries=[]), "invalid_batch"),
        (dict(kind="record", record_id="../other"), "invalid_record_id"),
        (dict(kind="instructions", section="object_gt"), "invalid_section"),
        (dict(kind="execute"), "invalid_kind"),
    ],
)
def test_invalid_query_is_recoverable_not_host_fatal(
    pending, query_request, code, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid selection must not invoke a reader")

    monkeypatch.setattr(api.subprocess, "run", forbidden)
    before = snapshot(pending.root)
    result = pending.call(query_request)
    assert result["evidence"]["status"] == "error"
    assert result["evidence"]["error"]["code"] == code
    assert result["evidence"]["review_preserved"] and result["data"] is None
    assert result["view_images"] == [] and "error" not in result
    assert snapshot(pending.root) == before


def test_history_cannot_cross_episode_or_read_unrecorded_future(pending, tmp_path):
    row = pending.rows[1]
    outside = tmp_path / "foreign.png"
    Image.new("RGB", (10, 10)).save(outside)
    row["after_images"][1]["path"] = str(outside)
    write(pending.manifest, dict(episode_id="this-episode", transitions=pending.rows))
    assert pending.call(history())["evidence"]["error"]["code"] == "cross_episode_path"
    write(pending.manifest, dict(episode_id="other-episode", transitions=pending.rows))
    assert (
        pending.call(history())["evidence"]["error"]["code"] == "cross_episode_history"
    )
    write(pending.manifest, dict(episode_id="this-episode", transitions=[]))
    assert pending.call(history())["evidence"]["error"]["code"] == "ack_not_recorded"


def test_public_record_only_validated_past_and_not_object_truth(pending, tmp_path):
    path = pending.root / "delegation/memory/record-0020.json"
    row = dict(
        assessment=dict(outcome="uncertain"),
        acknowledged_operation=dict(start_step=1950, end_step=1952),
    )
    write(path, row)
    result = pending.call(dict(kind="record", record_id="record-0020"))
    assert result["data"]["record"] == row
    assert "not object truth" in result["data"]["meaning"]
    row["acknowledged_operation"]["end_step"] = 1960
    write(path, row)
    assert (
        pending.call(dict(kind="record", record_id="record-0020"))["evidence"]["error"][
            "code"
        ]
        == "future_or_invalid_record"
    )
    path.unlink()
    foreign = write(tmp_path / "secret.json", row)
    path.symlink_to(foreign)
    assert (
        pending.call(dict(kind="record", record_id="record-0020"))["evidence"]["error"][
            "code"
        ]
        == "cross_episode_path"
    )


def test_instructions_restore_all_types_and_fresh_current_phase_without_cache_commit(
    pending,
):
    from event_trigger.policy_agent.robodojo.skill.instruction_delivery import SHARED, METHOD

    for relative in (
        *SHARED,
        "context/skills/robot-grasp-mix/gate.md",
        METHOD["robot-grasp-mix"],
    ):
        write_path = pending.root / "episode/agent" / relative
        write_path.parent.mkdir(parents=True, exist_ok=True)
        write_path.write_text("Authoritative full rule for " + relative)
    cache = (
        pending.root
        / "delegation/workers"
        / pending.worker
        / "presentation/delivery_cache.json"
    )
    write(
        cache,
        dict(
            generation=0,
            committed=dict(standing=dict(skill_route=dict(skill="robot-grasp-mix"))),
        ),
    )
    before = snapshot(pending.root)
    result = pending.call(dict(kind="instructions", section="contract"))
    data = result["data"]
    assert data[
        "types_added"
    ]  # Recover full interned definitions, despite view.types_added={}.
    assert decode_contract(data["decision_contract"], data["types_added"]) == expanded(
        pending.schema
    )
    phase = pending.call(dict(kind="instructions", section="current_phase"))["data"]
    assert "Authoritative full rule" in phase["input_guide"]
    assert len(phase["sources"]) == 4 and phase["cache_committed"] is False
    assert phase["skill_route"]["instructions_on_entry"] is True
    help_text = pending.call(dict(kind="instructions", section="history"))["data"]
    assert "worker_helper" in help_text["call"] and "reader_path" not in help_text
    assert snapshot(pending.root) == before


@pytest.mark.parametrize(
    "change",
    [
        "thread",
        "active",
        "assignment",
        "prepared",
        "input",
        "view",
        "schema",
        "staged",
        "retired",
        "decision",
        "compaction",
        "terminal",
        "recovery",
    ],
)
def test_real_binding_damage_is_fatal_not_recoverable_query(
    pending, monkeypatch, change
):
    if change == "thread":
        monkeypatch.setenv("CODEX_THREAD_ID", "another-thread")
    elif change in ("active", "assignment", "prepared"):
        path = (
            pending.root / "delegation/active_worker.json"
            if change == "active"
            else pending.folder / (change + ".json")
        )
        value = json.loads(path.read_text())
        value["worker_id"] = "worker-9999"
        write(path, value)
    elif change == "input":
        write(pending.native / "input.json", dict(episode_id="changed"))
    elif change == "view":
        write(pending.folder / "view.json", {})
    elif change == "schema":
        write(pending.native / "schema.json", {})
    elif change == "compaction":
        write(
            pending.root
            / "delegation/agents"
            / pending.thread
            / "controller_token_usage.json",
            dict(context_compaction_generation=1),
        )
    elif change == "recovery":
        write(
            pending.folder / "prepared.json",
            dict(pending.prepared, recovery_pending=True),
        )
    else:
        path = {
            "staged": pending.folder / "staged.json",
            "retired": pending.native / "retired.json",
            "decision": pending.native / "decision.json",
            "terminal": pending.root / "result.json",
        }[change]
        write(path, {})
    expected = (
        api.DeliveryIncomplete if change == "compaction" else api.EvidenceBindingError
    )
    with pytest.raises(expected):
        pending.call(dict(kind="instructions", section="history"))


@pytest.mark.parametrize(
    "output,code",
    [
        ("Traceback: not JSON", "reader_invalid_json"),
        ("[{}]", "reader_invalid_result"),
        ('[{"image_path": "/outside/strip.png"}]', "cross_episode_path"),
        ('[{"image_path": 42}]', "reader_invalid_result"),
        ('[{"reuse_batch_result": 9}]', "reader_invalid_result"),
    ],
)
def test_reader_bad_results_preserve_pending_review(pending, monkeypatch, output, code):
    monkeypatch.setattr(
        api.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=output, stderr=""),
    )
    result = pending.call(history())
    assert result["evidence"]["error"]["code"] == code
    assert result["evidence"]["context_preserved"]
    assert not (pending.folder / "staged.json").exists()


def test_reader_transport_failure_is_structured_and_ticket_is_rechecked(
    pending, monkeypatch
):
    monkeypatch.setattr(
        api.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=143, stdout="", stderr="transport ended"
        ),
    )
    assert pending.call(history())["evidence"]["error"]["exit_code"] == 143

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 30)

    monkeypatch.setattr(api.subprocess, "run", timeout)
    assert pending.call(history())["evidence"]["error"]["code"] == "reader_unavailable"

    def changed(*args, **kwargs):
        event = deepcopy(pending.event)
        event["step_id"] += 1
        write(pending.root / "current_event.json", event)
        return SimpleNamespace(returncode=0, stdout='[{"image_path":null}]', stderr="")

    monkeypatch.setattr(api.subprocess, "run", changed)
    with pytest.raises(api.EvidenceBindingError, match="changed"):
        pending.call(history())
