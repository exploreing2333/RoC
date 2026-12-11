"""Synthetic delegated routing, actual-recipient receipts and whole-attempt usage."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import shutil

import pytest

from event_trigger.launcher.local_channel import atomic
from event_trigger.launcher import delegation as d
from event_trigger.launcher.delegated_usage import DelegatedUsage
from event_trigger.launcher.delegate_helper import coordinator_source, worker_source, prefix


def fixture(tmp_path, monkeypatch):
    root = tmp_path / "episode"
    root.mkdir()
    atomic(
        root / "config.json",
        dict(
            agent=dict(
                decision_mode="delegated_v2",
                delegation=dict(
                    worker_lifetime="bounded_window", max_reviews_per_worker=6
                ),
            )
        ),
    )
    (root / "episode/agent").mkdir(parents=True)
    (root / "episode/agent/NOTES.md").write_text("")
    monkeypatch.setenv("CODEX_THREAD_ID", "coordinator")
    monkeypatch.setattr(
        d,
        "register",
        lambda root, role, worker_id=None: dict(thread_id=d.identity(), role=role),
    )
    monkeypatch.setattr(d, "bind_actor", lambda *a: None)
    monkeypatch.setattr(d.DelegatedUsage, "refresh", lambda self: {})
    return root


def event(root, n, *, entry=0, owner="system0"):
    directory = root / "events" / f"local-{n:04d}"
    packet = dict(
        episode_id="one",
        request_id="request-" + str(n),
        step_id=n * 4,
        owner=owner,
        observation_path=str(directory / "observation.json"),
        system05=dict(
            instance_id="stage_0",
            current_subtask="Synthetic goal",
            approved_completed_subtasks=[],
        ),
        mixed_control=dict(entry_step_id=entry, goals=dict(left="acquire")),
    )
    atomic(directory / "input.json", packet)
    schema = dict(
        type="object",
        properties=dict(
            decision=dict(
                type="object",
                properties=dict(
                    mode=dict(type="string", enum=["approve"]),
                    steps=dict(type="integer", minimum=1, maximum=32),
                ),
                required=["mode", "steps"],
                additionalProperties=False,
            )
        ),
        required=["decision"],
        additionalProperties=False,
    )
    atomic(directory / "schema.json", schema)
    e = dict(
        event_id=f"local-{n:04d}",
        index=n,
        step_id=n * 4,
        request_id=packet["request_id"],
        input_path=str(directory / "input.json"),
        schema_path=str(directory / "schema.json"),
        input_sha256=d.sha(directory / "input.json"),
        context_generation=0,
        images=[],
        decision_path=str(directory / "decision.json"),
        delivered_path=str(directory / "delivered.json"),
    )
    atomic(directory / "event.json", e)
    atomic(root / "current_event.json", e)
    return e


def staged(root, e, assignment):
    directory = root / "delegation/events" / e["event_id"]
    atomic(directory / "view.json", dict(current="synthetic exact public evidence"))
    prepared = dict(
        worker_id=assignment["worker_id"],
        thread_id="worker-thread",
        view_sha256=d.sha(directory / "view.json"),
        images=[],
        instruction_after=["shared rules"],
        native_compactions=0,
    )
    atomic(directory / "prepared.json", prepared)
    record = dict(
        event_id=e["event_id"],
        input_sha256=e["input_sha256"],
        worker_id=assignment["worker_id"],
        worker_thread_id="worker-thread",
        view_sha256=prepared["view_sha256"],
        decision=dict(mode="approve", steps=4),
    )
    atomic(directory / "staged.json", record)
    return directory


def test_worker_reuse_and_rotation_follow_real_window_and_completed_review_limit(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    first = d.assign(root, event(root, 0))
    assert first["worker_id"] == "worker-0000" and not first["reuse_worker"]
    for n in range(1, 6):
        active = d.read(root / "delegation/active_worker.json")
        active["reviews"] = n
        atomic(root / "delegation/active_worker.json", active)
        row = d.assign(root, event(root, n))
        assert row["worker_id"] == "worker-0000" and row["reuse_worker"]
    active["reviews"] = 6
    atomic(root / "delegation/active_worker.json", active)
    assert d.assign(root, event(root, 6))["worker_id"] == "worker-0001"
    assert d.assign(root, event(root, 7, entry=28))["worker_id"] == "worker-0001"
    assert (
        d.assign(root, event(root, 8, entry=28, owner="gpt"))["worker_id"]
        == "worker-0002"
    )


def test_goal_declaration_within_the_same_interaction_does_not_force_worker_restart(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    first = d.assign(root, event(root, 0))
    e = event(root, 1)
    packet = d.read(e["input_path"])
    packet["mixed_control"]["goals"] = {"left": "press"}
    atomic(e["input_path"], packet)
    e["input_sha256"] = d.sha(e["input_path"])
    atomic(root / "events" / e["event_id"] / "event.json", e)
    atomic(root / "current_event.json", e)
    follow = d.assign(root, e)
    assert follow["worker_id"] == first["worker_id"] and follow["reuse_worker"]


def test_coordinator_metadata_does_not_contain_images_candidate_or_decision(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    event(root, 0)
    result = d.step(root)
    assert set(result) == {
        "finished",
        "event_id",
        "step_id",
        "worker_id",
        "reuse_worker",
        "worker_task",
        "worker_spawn",
        "instruction",
    }
    assert not {"input", "view_images", "decision", "system0_proposal"} & set(result)
    assert "Do not create other agents" in result["worker_task"]


def test_relay_checks_worker_evidence_and_commits_once_without_motion(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    e = event(root, 0)
    a = d.assign(root, e)
    directory = staged(root, e, a)
    d.relay(root, e)
    assert d.read(e["decision_path"]) == dict(decision=dict(mode="approve", steps=4))
    receipt = d.read(e["delivered_path"])
    assert receipt["evidence_recipient_thread_id"] == "worker-thread"
    assert receipt["coordinator_thread_id"] == "coordinator"
    assert d.read(root / "delegation/active_worker.json")["reviews"] == 1


def test_interrupted_relay_finishes_bookkeeping_without_rewriting_native_decision(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    e = event(root, 0)
    a = d.assign(root, e)
    directory = staged(root, e, a)
    original = d.atomic

    def interrupted(path, value):
        if Path(path).name == "active_worker.json":
            raise OSError("Synthetic interruption after native decision publication")
        return original(path, value)

    monkeypatch.setattr(d, "atomic", interrupted)
    with pytest.raises(OSError):
        d.relay(root, e)
    monkeypatch.setattr(d, "atomic", original)
    before = Path(e["decision_path"]).stat().st_mtime_ns
    d.relay(root, e)
    assert Path(e["decision_path"]).stat().st_mtime_ns == before
    assert (directory / "relayed.json").exists()
    assert d.read(root / "delegation/active_worker.json")["reviews"] == 1
    d.relay(root, e)
    assert d.read(root / "delegation/active_worker.json")["reviews"] == 1


@pytest.mark.parametrize("mutation", ["input", "view", "worker", "retired"])
def test_changed_or_retired_evidence_never_authorizes_relay(
    tmp_path, monkeypatch, mutation
):
    root = fixture(tmp_path, monkeypatch)
    e = event(root, 0)
    a = d.assign(root, e)
    directory = staged(root, e, a)
    record = d.read(directory / "staged.json")
    if mutation == "input":
        record["input_sha256"] = "wrong"
    elif mutation == "view":
        atomic(directory / "view.json", dict(current="changed"))
    elif mutation == "worker":
        record["worker_thread_id"] = "other-thread"
    else:
        atomic(
            root / "events" / e["event_id"] / "retired.json", dict(physical_actions=0)
        )
    atomic(directory / "staged.json", record)
    with pytest.raises((ValueError, TypeError)):
        d.relay(root, e)
    assert (
        not Path(e["decision_path"]).exists() and not Path(e["delivered_path"]).exists()
    )


def test_capsule_keeps_acknowledged_current_stage_corrections_without_promoting_judgment(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    notes = []
    for n in range(12):
        row = dict(
            stage=dict(instance_id="stage_0"),
            decision=dict(
                mode="eef" if n == 0 else "approve",
                assessment=dict(
                    execution_status="uncertain", current_subgoal="Synthetic correction"
                ),
            ),
            acknowledged_operation=dict(start_step=n, end_step=n + 1, executed_steps=1),
        )
        notes.append(
            f"<!-- accepted-decision:{n} -->\n```json\n" + json.dumps(row) + "\n```\n"
        )
    (root / "episode/agent/NOTES.md").write_text("".join(notes))
    capsule = d.acknowledged_memory(
        root, dict(step_id=12, system05=dict(instance_id="stage_0"))
    )
    assert len(capsule["entries"]) == 3
    assert capsule["entries"][0]["decision"]["mode"] == "eef"
    assert "do not prove object outcomes" in capsule["meaning"]
    with pytest.raises(ValueError, match="Future ACK"):
        d.acknowledged_memory(root, dict(step_id=10))


def test_generated_worker_bootstrap_runs_real_cli_and_registers_before_view(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    e = event(root, 0)
    a = d.assign(root, e)
    from event_trigger.paths import PROJECT_ROOT

    atomic(root / "launch_manifest.json", dict(framework_source=str(PROJECT_ROOT)))
    codex_home = tmp_path / "codex-fixture"
    logs = codex_home / "sessions/2026/10/24"
    logs.mkdir(parents=True)
    (logs / "rollout-bootstrap-worker.jsonl").write_text("")
    command = d.worker_command(root, a["worker_id"], e["event_id"])
    run = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        timeout=20,
        env=dict(
            os.environ, CODEX_HOME=str(codex_home), CODEX_THREAD_ID="bootstrap-worker"
        ),
    )
    assert run.returncode == 0, run.stderr
    source = json.loads(run.stdout)["source"]
    assert "--action view" in source and "--action decide" in source
    binding = d.read(root / "delegation/agents/bootstrap-worker/actor_binding.json")
    assert (
        binding["role"] == "decision_worker" and binding["worker_id"] == a["worker_id"]
    )
    assert not (root / "delegation/events" / e["event_id"] / "view.json").exists()
    assert not Path(e["decision_path"]).exists()


def test_usage_sums_all_agents_deduplicates_responses_and_ignores_worker_final(
    tmp_path,
):
    root = tmp_path
    for i, role in enumerate(["coordinator", "decision_worker"]):
        name = "thread" + str(i)
        slot = root / "delegation/agents" / name
        slot.mkdir(parents=True)
        log = tmp_path / (name + ".jsonl")
        usage = dict(
            input_tokens=100 + i * 100,
            cached_input_tokens=80,
            output_tokens=10,
            reasoning_output_tokens=5,
            total_tokens=110 + i * 100,
        )
        rows = [
            dict(
                type="token_usage_record",
                timestamp="2026-10-24T00:00:00Z",
                payload=dict(
                    thread_id=name,
                    response_id="response" + str(i),
                    thread_token_usage=usage,
                    usage=usage,
                ),
            )
        ]
        if role == "decision_worker":
            rows.append(
                dict(
                    type="response_item",
                    timestamp="2026-10-24T00:00:01Z",
                    payload=dict(
                        type="message",
                        role="assistant",
                        phase="final_answer",
                        content=[],
                    ),
                )
            )
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))
        atomic(
            slot / "actor_binding.json",
            dict(thread_id=name, session_path=str(log), role=role),
        )
    collector = DelegatedUsage(root)
    first = collector.refresh()
    assert first["total"]["totalTokens"] == 320
    assert first["total"]["inputTokens"] == 300
    second = collector.refresh()
    assert second == first
    result = d.read(root / "controller_token_usage.json")
    assert result["actor_finished_at"] is None
    assert (
        result["provider_response_count"] == 2
        and result["provider_response_accounting_complete"]
    )
    assert result["snapshot_minus_unique_tokens"] == 0
    assert result["agents"][1]["actor_finished_at"] is not None
    assert result["context_compaction_generation"] == 0
    # A worker assigned but not yet bound cannot silently become zero cost.
    (root / "delegation/workers/worker-0099").mkdir(parents=True)
    collector.refresh()
    pending = d.read(root / "controller_token_usage.json")
    assert pending["unregistered_worker_cost_unknown"]
    assert "worker-0099" in pending["unbound_workers"]
    assert not pending["provider_response_accounting_complete"]


def test_usage_preserves_partial_last_line_then_collects_real_completion(tmp_path):
    slot = tmp_path / "delegation/agents/worker"
    slot.mkdir(parents=True)
    log = tmp_path / "worker.jsonl"
    record = dict(
        type="token_usage_record",
        timestamp="2026-10-24T00:00:00Z",
        payload=dict(
            thread_id="worker",
            response_id="one",
            thread_token_usage=dict(input_tokens=12, output_tokens=3, total_tokens=15),
            usage=dict(input_tokens=12, output_tokens=3, total_tokens=15),
        ),
    )
    text = json.dumps(record)
    log.write_text(text[:40])
    atomic(
        slot / "actor_binding.json",
        dict(thread_id="worker", session_path=str(log), role="decision_worker"),
    )
    usage = DelegatedUsage(tmp_path)
    assert usage.refresh()["total"]["totalTokens"] == 0
    log.write_text(text + "\n")
    assert usage.refresh()["total"]["totalTokens"] == 15


@pytest.mark.parametrize("review_limit,terminal", [(6, True), (2, False)])
def test_one_coordinator_pump_relays_a_whole_window_without_model_handshakes(
    tmp_path, monkeypatch, review_limit, terminal
):
    root = fixture(tmp_path, monkeypatch)
    atomic(
        root / "config.json",
        dict(
            agent=dict(
                decision_mode="delegated_v2",
                delegation=dict(
                    worker_lifetime="bounded_window",
                    max_reviews_per_worker=review_limit,
                ),
            )
        ),
    )
    monkeypatch.setattr(
        d,
        "identity",
        lambda: (
            "worker-thread"
            if threading.current_thread().name == "synthetic-worker"
            else "coordinator"
        ),
    )
    first = event(root, 0)
    assignment = d.assign(root, first)
    worker_id = assignment["worker_id"]
    ended = threading.Event()
    errors = []
    advance_calls = []
    monkeypatch.setattr(d, "worker_finished", lambda *a: ended.is_set())
    total = 3 if terminal else review_limit

    def advance(root, completed):
        old = d.read(root / "events" / completed / "event.json")
        d.relay(root, old)
        advance_calls.append(completed)
        n = old["index"] + 1
        if terminal and n == total:
            atomic(
                root / "result.json",
                dict(native_success=False, native_actions=total * 4),
            )
            return dict(finished=True, record_path=str(root / "result.json"))
        nxt = event(root, n)
        a = d.assign(root, nxt)
        return dict(
            finished=False,
            event_id=nxt["event_id"],
            worker_id=a["worker_id"],
            reuse_worker=a["reuse_worker"],
        )

    monkeypatch.setattr(d, "step", advance)

    def worker():
        try:
            n = 0
            while True:
                e = d.read(root / "events" / f"local-{n:04d}" / "event.json")
                a = d.read(
                    root / "delegation/events" / e["event_id"] / "assignment.json"
                )
                staged(root, e, a)
                signal = d.await_next(root, worker_id, e["event_id"])
                if signal["window_done"]:
                    break
                assert signal["next_event_id"] == f"local-{n + 1:04d}"
                n += 1
        except BaseException as error:
            errors.append(error)
        finally:
            ended.set()

    thread = threading.Thread(target=worker, name="synthetic-worker", daemon=True)
    thread.start()
    result = d.pump(root, worker_id, first["event_id"])
    thread.join(timeout=3)
    assert not errors and not thread.is_alive()
    assert len(advance_calls) == total
    assert result["finished"] == terminal
    if not terminal:
        assert result["worker_id"] != worker_id and not result["reuse_worker"]
        pending = d.read(root / "current_event.json")
        assert not Path(pending["decision_path"]).exists()  # Routing is no approval.
    before = {
        p: p.stat().st_mtime_ns for p in (root / "events").glob("*/decision.json")
    }
    assert d.pump(root, worker_id, first["event_id"]) == result
    assert {p: p.stat().st_mtime_ns for p in before} == before  # Resume never replays.


def test_recorded_helper_keeps_runtime_commands_on_frozen_source(tmp_path):
    frozen = tmp_path / "frozen"
    (frozen / "src").mkdir(parents=True)
    atomic(tmp_path / "launch_manifest.json", dict(framework_source=str(frozen)))
    command = prefix(tmp_path)
    assert "PYTHONPATH=" + str(frozen / "src") in command
    (frozen / "src").rmdir()
    with pytest.raises(ValueError, match="no live-source fallback"):
        prefix(tmp_path)


@pytest.mark.parametrize("new_owner", ["coordinator", "different-owner"])
def test_pump_recovery_reads_latest_cursor_only_after_acquiring_the_lock(
    tmp_path, monkeypatch, new_owner
):
    root = fixture(tmp_path, monkeypatch)
    e = event(root, 0)
    a = d.assign(root, e)
    worker_id = a["worker_id"]
    path = d.worker_directory(root, worker_id) / "pump_cursor.json"
    cursor = dict(
        coordinator_thread_id="coordinator",
        first_event_id=e["event_id"],
        event_id=e["event_id"],
        phase="awaiting_staged",
    )
    atomic(path, cursor)
    expected = dict(finished=True, record_path="synthetic-terminal")

    def acquired(*args):
        # Simulate the older pump completing while this recovery call waits.
        atomic(
            path,
            dict(
                cursor,
                coordinator_thread_id=new_owner,
                phase="window_done",
                next_metadata=expected,
            ),
        )

    monkeypatch.setattr(d.fcntl, "flock", acquired)
    monkeypatch.setattr(d, "worker_finished", lambda *args: True)

    def stale_step(*args):
        raise AssertionError("Recovery used its stale pre-lock cursor")

    monkeypatch.setattr(d, "step", stale_step)
    if new_owner == "coordinator":
        assert d.pump(root, worker_id, e["event_id"]) == expected
    else:
        with pytest.raises(ValueError, match="another owner"):
            d.pump(root, worker_id, e["event_id"])
    assert not Path(e["decision_path"]).exists()
