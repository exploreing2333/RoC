import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from event_trigger.launcher import latest, local_campaign
from event_trigger.launcher.local_channel import atomic


def cohort(tmp_path, monkeypatch, decision_mode="single", controller="local"):
    root = tmp_path / "cohort"

    def freeze(plan):
        release = Path(plan["output"])
        (release / "framework_source").mkdir(parents=True)
        (release / "launcher_source").mkdir()
        (release / "framework_source/module.py").write_text("frozen")
        atomic(
            release / "source_snapshot.json",
            {
                "files": {
                    "framework_source/module.py": hashlib.sha256(b"frozen").hexdigest()
                }
            },
        )
        atomic(
            release / "config.json",
            dict(agent=dict(decision_mode=plan["decision_mode"])),
        )
        return release, release / "framework_source", release / "launcher_source"

    monkeypatch.setattr(latest, "freeze", freeze)
    config = dict(
        framework_root=str(tmp_path / "source"),
        deployment_config=str(tmp_path / "deployment.json"),
        output_root=str(tmp_path),
        task="test_task",
        seed=0,
        episode_index=0,
        controller=controller,
        python="/python",
    )
    local_campaign.initialize(
        config,
        root,
        count=3,
        seed=100000,
        decision_mode=decision_mode,
        resident_models=False,
    )
    return root


def test_blocking_codex_transport_is_pinned_through_campaign_launch(
    tmp_path, monkeypatch
):
    root = cohort(tmp_path, monkeypatch, controller="codex")
    plan = json.loads((root / "campaign.json").read_text())
    assert plan["controller"] == "codex" and plan["decision_mode"] == "single"
    calls = []
    monkeypatch.setattr(
        local_campaign.subprocess,
        "Popen",
        lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(pid=12345),
    )
    local_campaign.launch_next(root)
    assert calls[0][5:8] == ["run", "--controller", "codex"]


@pytest.mark.parametrize("explicit,expected", [(None, "codex"), ("local", "local")])
def test_cli_revision_preserves_transport_unless_explicitly_changed(
    tmp_path, monkeypatch, explicit, expected
):
    from event_trigger.launcher import startup

    root = cohort(tmp_path, monkeypatch, controller="codex")
    monkeypatch.setattr(latest, "load_profile", lambda: dict(controller="local"))
    received = []
    monkeypatch.setattr(
        local_campaign,
        "revise",
        lambda config, *args, **kw: received.append(config) or {},
    )
    args = [
        "campaign",
        "revise",
        "--output",
        str(root),
        "--reason",
        "User-authorized source update",
    ]
    if explicit:
        args.extend(["--controller", explicit])
    latest.main(args)
    assert received[0]["controller"] == expected


def test_frozen_cohort_keeps_native_failures_and_infrastructure_separate(
    tmp_path, monkeypatch
):
    root = cohort(tmp_path, monkeypatch)
    plan = json.loads((root / "campaign.json").read_text())
    assert [(r["seed"], r["episode_index"]) for r in plan["cohort"]] == [
        (100000, 0),
        (100001, 1),
        (100002, 2),
    ]
    for row, result in zip(
        plan["cohort"],
        [
            dict(native_success=True),
            dict(native_success=False),
            dict(native_success=False),
        ],
    ):
        run = Path(row["output"])
        run.mkdir(parents=True)
        atomic(run / "result.json", result)
        atomic(
            run / "controller_token_usage.json",
            dict(
                usage=dict(
                    input_tokens=90,
                    cached_input_tokens=80,
                    output_tokens=10,
                    total_tokens=100,
                )
            ),
        )
    atomic(
        Path(plan["cohort"][2]["output"]) / "failure.json", dict(error="host contract")
    )
    report = local_campaign.status(root)
    assert [r["classification"] for r in report["episodes"]] == [
        "native_success",
        "native_failure",
        "infrastructure_incomplete",
    ]
    assert report["completed"] == 2
    assert report["total_controller_tokens"] == 300


@pytest.mark.parametrize(
    "kind", ["evidence_blocked", "controller_blocked", "budget_blocked"]
)
def test_retained_controller_hold_is_not_running_or_scored_and_blocks_new_launch(
    tmp_path, monkeypatch, kind
):
    root = cohort(tmp_path, monkeypatch)
    row = json.loads((root / "campaign.json").read_text())["cohort"][0]
    run = Path(row["output"])
    filename = (
        "budget_admission_stop.json"
        if kind == "budget_blocked"
        else "evidence_blocked.json"
    )
    atomic(
        run / "delegation" / filename,
        dict(
            scene_retained=True,
            new_model_calls_allowed=False,
            controller_blocked=kind == "controller_blocked",
            reason="Retained synthetic host hold",
        ),
    )
    atomic(root / "hosts" / (run.name + ".json"), dict(pid=12345, output=str(run)))
    atomic(run / "controller_token_usage.json", dict(usage=dict(total_tokens=123)))
    monkeypatch.setattr(
        local_campaign.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail(
            "An existing controller hold cannot launch another scene"
        ),
    )
    report = local_campaign.status(root)
    assert report["episodes"][0]["classification"] == kind
    assert report["completed"] == report["native_successes"] == 0
    assert report["total_controller_tokens"] == 123
    assert local_campaign.launch_next(root)["held"]
    atomic(run / "result.json", dict(native_success=False))
    assert (
        local_campaign.status(root)["episodes"][0]["classification"] == "native_failure"
    )


def test_next_launch_uses_frozen_local_channel_without_model_process(
    tmp_path, monkeypatch
):
    root = cohort(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        local_campaign.subprocess,
        "Popen",
        lambda cmd, **kw: calls.append((cmd, kw)) or SimpleNamespace(pid=12345),
    )
    receipt = local_campaign.launch_next(root)
    cmd, options = calls[0]
    assert receipt["started"]
    assert cmd[4] == str(root / "release/framework_source")
    assert cmd[5:8] == ["run", "--controller", "local"]
    assert options["env"]["PYTHONPATH"] == str(root / "release/launcher_source/src")
    assert local_campaign.status(root)["episodes"][0]["classification"] == "running"
    monkeypatch.setattr(local_campaign.os, "kill", lambda *args: None)
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: (
            "12345 (python) S 0"
            if str(p) == "/proc/12345/stat"
            else original(p, *a, **kw)
        ),
    )
    assert local_campaign.launch_next(root)["waiting_for_pid"] == 12345
    assert len(calls) == 1


def test_modified_frozen_release_cannot_launch(tmp_path, monkeypatch):
    root = cohort(tmp_path, monkeypatch)
    (root / "release/framework_source/module.py").write_text("changed")
    with pytest.raises(RuntimeError, match="source changed"):
        local_campaign.launch_next(root)


@pytest.mark.parametrize("mode", ["single", "delegated_v2"])
def test_explicit_topology_survives_freeze_launch_and_revision(
    tmp_path, monkeypatch, mode
):
    root = cohort(tmp_path, monkeypatch, decision_mode=mode)
    before = json.loads((root / "campaign.json").read_text())
    assert before["decision_mode"] == mode
    assert (
        json.loads(Path(before["config"]).read_text())["agent"]["decision_mode"] == mode
    )
    calls = []
    monkeypatch.setattr(
        local_campaign.subprocess,
        "Popen",
        lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(pid=987654321),
    )
    local_campaign.launch_next(root)
    assert calls[0][calls[0].index("--decision-mode") + 1] == mode
    config = dict(
        framework_root=str(tmp_path / "source"),
        deployment_config=before["config"],
        output_root=str(tmp_path),
        task="test_task",
        seed=0,
        episode_index=0,
        controller="local",
        python="/python",
    )
    local_campaign.revise(config, root, reason="Synthetic topology preservation check")
    after = json.loads((root / "campaign.json").read_text())
    assert after["decision_mode"] == mode
    assert (
        json.loads(Path(after["config"]).read_text())["agent"]["decision_mode"] == mode
    )


def test_repair_keeps_completed_results_and_failed_attempt_costs(tmp_path, monkeypatch):
    root = cohort(tmp_path, monkeypatch)
    before = json.loads((root / "campaign.json").read_text())
    first, second, third = before["cohort"]
    atomic(Path(first["output"]) / "result.json", dict(native_success=True))
    atomic(
        Path(first["output"]) / "controller_token_usage.json",
        dict(usage=dict(total_tokens=100)),
    )
    atomic(Path(second["output"]) / "failure.json", dict(error="stale context"))
    atomic(
        Path(second["output"]) / "controller_token_usage.json",
        dict(usage=dict(total_tokens=123)),
    )
    atomic(root / "ATTENTION.json", dict(error="stale context"))
    config = dict(
        framework_root=str(tmp_path / "newsource"),
        deployment_config=before["config"],
        output_root=str(tmp_path),
        task="test_task",
        seed=0,
        episode_index=0,
        controller="local",
        python="/python",
    )
    report = local_campaign.revise(config, root, reason="Fix pending context delivery")
    after = json.loads((root / "campaign.json").read_text())
    assert after["cohort"][0]["output"] == first["output"]
    assert after["cohort"][1]["output"] != second["output"]
    assert after["cohort"][2]["output"] == third["output"]
    assert after["cohort"][1]["previous_attempts"][0]["output"] == second["output"]
    assert report["retired_attempt_tokens"] == 123
    assert report["total_controller_tokens"] == 223
    assert report["completed"] == 1
    assert Path(before["release"]).is_dir() and Path(after["release"]).is_dir()
    assert (root / "ATTENTION_retired_v2.json").exists()


def test_repair_cannot_replace_a_live_hosts_release(tmp_path, monkeypatch):
    import os

    root = cohort(tmp_path, monkeypatch)
    atomic(root / "hosts/running.json", dict(pid=os.getpid()))
    with pytest.raises(RuntimeError, match="live host"):
        local_campaign.revise({}, root, reason="repair")


def test_revision_preserves_cancelled_run_and_launches_next_seed(tmp_path, monkeypatch):
    root = cohort(tmp_path, monkeypatch)
    before = json.loads((root / "campaign.json").read_text())
    first, cancelled, pending = before["cohort"]
    atomic(Path(first["output"]) / "result.json", dict(native_success=True))
    atomic(
        Path(first["output"]) / "controller_token_usage.json",
        dict(usage=dict(total_tokens=100)),
    )
    result = dict(
        native_success=False,
        early_stopped=True,
        reason="operator_cancelled",
        native_actions=2868,
    )
    result_path = Path(cancelled["output"]) / "result.json"
    atomic(result_path, result)
    original_result = result_path.read_bytes()
    atomic(Path(cancelled["output"]) / "operator_cancelled.json", dict(step_id=2868))
    atomic(
        Path(cancelled["output"]) / "controller_token_usage.json",
        dict(usage=dict(total_tokens=123)),
    )
    config = dict(
        framework_root=str(tmp_path / "newsource"),
        deployment_config=before["config"],
        output_root=str(tmp_path),
        task="test_task",
        seed=0,
        episode_index=0,
        controller="local",
        python="/python",
    )
    report = local_campaign.revise(
        config, root, reason="User cancelled this run and requests the next seed"
    )
    after = json.loads((root / "campaign.json").read_text())
    assert after["cohort"] == before["cohort"]
    assert report["episodes"][1]["classification"] == "operator_cancelled"
    assert report["operator_cancellations"] == 1
    assert report["completed"] == 1 and report["native_successes"] == 1
    assert (
        report["total_controller_tokens"] == 223
        and report["retired_attempt_tokens"] == 0
    )
    assert result_path.read_bytes() == original_result
    calls = []
    monkeypatch.setattr(
        local_campaign.subprocess,
        "Popen",
        lambda command, **kwargs: calls.append(command) or SimpleNamespace(pid=12345),
    )
    receipt = local_campaign.launch_next(root)
    assert receipt["started"] and receipt["output"] == pending["output"]
    assert calls[0][calls[0].index("--seed") + 1] == "100002"


@pytest.mark.parametrize("record", ["receipt", "result"])
def test_confirmed_cancellation_is_separate_with_either_host_record(
    tmp_path, monkeypatch, record
):
    root = cohort(tmp_path, monkeypatch)
    run = Path(json.loads((root / "campaign.json").read_text())["cohort"][0]["output"])
    if record == "receipt":
        atomic(run / "operator_cancelled.json", dict(step_id=12))
    else:
        atomic(
            run / "result.json", dict(native_success=False, reason="operator_cancelled")
        )
    report = local_campaign.status(root)
    assert report["episodes"][0]["classification"] == "operator_cancelled"
    assert report["operator_cancellations"] == 1 and report["completed"] == 0


def test_cancel_request_does_not_override_a_native_completed_result(
    tmp_path, monkeypatch
):
    root = cohort(tmp_path, monkeypatch)
    run = Path(json.loads((root / "campaign.json").read_text())["cohort"][0]["output"])
    atomic(
        run / "cancel_requested.json",
        dict(reason="User cancellation raced with completion"),
    )
    atomic(run / "result.json", dict(native_success=True, reason="native_terminal"))
    report = local_campaign.status(root)
    assert report["episodes"][0]["classification"] == "native_success"
    assert report["operator_cancellations"] == 0 and report["completed"] == 1


def test_two_host_slots_keep_cleanup_occupied_and_never_reclaim_a_seed(
    tmp_path, monkeypatch
):
    root = cohort(tmp_path, monkeypatch)
    before = json.loads((root / "campaign.json").read_text())
    alive, calls = set(), []
    original = Path.read_text

    def proc_read(path, *args, **kwargs):
        if str(path).startswith("/proc/"):
            return f"{path.parts[2]} (python) S 0"
        return original(path, *args, **kwargs)

    def kill(pid, signal):
        if pid not in alive:
            raise ProcessLookupError(pid)

    def launch(command, **options):
        pid = 50000 + len(calls)
        calls.append(command)
        alive.add(pid)
        return SimpleNamespace(pid=pid)

    monkeypatch.setattr(Path, "read_text", proc_read)
    monkeypatch.setattr(local_campaign.os, "kill", kill)
    monkeypatch.setattr(local_campaign.subprocess, "Popen", launch)
    first = local_campaign.launch_next(root)
    local_campaign.set_parallelism(
        root, 2, reason="User requests two concurrent episodes"
    )
    second = local_campaign.launch_next(root)
    assert first["output"] != second["output"]
    assert not local_campaign.launch_next(root)["started"]
    atomic(Path(first["output"]) / "result.json", dict(native_success=True))
    # Native terminal is not process cleanup: both GPU leases still count.
    assert not local_campaign.launch_next(root)["started"]
    alive.remove(first["pid"])
    third = local_campaign.launch_next(root)
    assert third["started"] and third["output"] not in (
        first["output"],
        second["output"],
    )
    assert len(calls) == 3
    after = json.loads((root / "campaign.json").read_text())
    for field in ("cohort", "config_sha256", "release_snapshot_sha256", "release"):
        assert after[field] == before[field]
    assert after["max_parallel_hosts"] == 2


def test_parallel_claims_serialize_under_campaign_lock(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    root = cohort(tmp_path, monkeypatch)
    local_campaign.set_parallelism(root, 2, reason="Two slots")
    calls = []
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: (
            "54321 (python) S 0"
            if str(p).startswith("/proc/")
            else original(p, *a, **kw)
        ),
    )
    monkeypatch.setattr(local_campaign.os, "kill", lambda *args: None)
    monkeypatch.setattr(
        local_campaign.subprocess,
        "Popen",
        lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(pid=54321 + len(calls)),
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(lambda _: local_campaign.launch_next(root), range(3)))
    started = [r for r in receipts if r["started"]]
    assert len(started) == 2
    assert len({r["output"] for r in started}) == 2
    assert len(calls) == 2


@pytest.mark.parametrize("workers", [None, 0, -1, True, 1.5])
def test_parallelism_rejects_invalid_limits(tmp_path, monkeypatch, workers):
    root = cohort(tmp_path, monkeypatch)
    before = (root / "campaign.json").read_bytes()
    with pytest.raises(ValueError, match="positive integer"):
        local_campaign.set_parallelism(root, workers, reason="invalid")
    assert (root / "campaign.json").read_bytes() == before


def test_barrier_drains_both_hosts_and_keeps_pending_seed_for_new_release(
    tmp_path, monkeypatch
):
    root = cohort(tmp_path, monkeypatch)
    before = json.loads((root / "campaign.json").read_text())
    local_campaign.set_parallelism(root, 2, reason="Two independent episodes")
    alive, calls = set(), []
    original_read = Path.read_text

    def proc_read(path, *args, **kwargs):
        if str(path).startswith("/proc/"):
            return f"{path.parts[2]} (python) S 0"
        return original_read(path, *args, **kwargs)

    def kill(pid, signal):
        if pid not in alive:
            raise ProcessLookupError(pid)

    def launch(command, **options):
        pid = 60000 + len(calls)
        calls.append(command)
        alive.add(pid)
        return SimpleNamespace(pid=pid)

    monkeypatch.setattr(Path, "read_text", proc_read)
    monkeypatch.setattr(local_campaign.os, "kill", kill)
    monkeypatch.setattr(local_campaign.subprocess, "Popen", launch)
    first, second = local_campaign.launch_next(root), local_campaign.launch_next(root)
    atomic(
        root / "SWITCH_BARRIER.json",
        dict(active=True, drain_runs=[first["output"], second["output"]]),
    )
    local_campaign.set_launch_barrier(
        root, True, reason="Use new prefix rules after both finish"
    )
    atomic(Path(first["output"]) / "result.json", dict(native_success=True))
    atomic(
        Path(first["output"]) / "controller_token_usage.json",
        dict(usage=dict(total_tokens=100)),
    )
    alive.remove(first["pid"])
    held = local_campaign.launch_next(root)
    assert held["held"] and not held["started"] and len(held["active_hosts"]) == 1
    atomic(Path(second["output"]) / "result.json", dict(native_success=False))
    atomic(
        Path(second["output"]) / "controller_token_usage.json",
        dict(usage=dict(total_tokens=200)),
    )
    with pytest.raises(RuntimeError, match="live host"):
        local_campaign.revise({}, root, reason="New prefix rules")
    alive.remove(second["pid"])
    assert local_campaign.launch_next(root)["held"]
    assert len(calls) == 2

    old_freeze = latest.freeze

    def new_freeze(plan):
        release, framework, launcher = old_freeze(plan)
        (framework / "module.py").write_text("new prefix rules")
        atomic(
            release / "source_snapshot.json",
            {
                "files": {
                    "framework_source/module.py": hashlib.sha256(
                        b"new prefix rules"
                    ).hexdigest()
                }
            },
        )
        return release, framework, launcher

    monkeypatch.setattr(latest, "freeze", new_freeze)
    config = dict(
        framework_root=str(tmp_path / "newsource"),
        deployment_config=before["config"],
        output_root=str(tmp_path),
        task="test_task",
        seed=0,
        episode_index=0,
        controller="local",
        python="/python",
    )
    report = local_campaign.revise(config, root, reason="New prefix rules")
    after = json.loads((root / "campaign.json").read_text())
    assert report["completed"] == 2 and report["total_controller_tokens"] == 300
    assert after["cohort"] == before["cohort"]
    assert after["config_sha256"] == before["config_sha256"]
    assert after["release_snapshot_sha256"] != before["release_snapshot_sha256"]
    assert Path(before["framework_source"], "module.py").read_text() == "frozen"
    assert local_campaign.launch_next(root)["held"]
    assert len(calls) == 2
    receipt = local_campaign.set_launch_barrier(
        root, False, reason="Verified new release and seed boundary"
    )
    assert receipt["barrier"]["drain_runs"] == [first["output"], second["output"]]
    third = local_campaign.launch_next(root)
    assert third["started"] and third["output"] == before["cohort"][2]["output"]
    assert calls[-1][4] == after["framework_source"]
    assert calls[-1][calls[-1].index("--seed") + 1] == "100002"
    assert len(calls) == 3


@pytest.mark.parametrize("payload", [None, {}, {"active": 1}, {"active": "false"}, "{"])
def test_invalid_barrier_blocks_launch_before_process_creation(
    tmp_path, monkeypatch, payload
):
    root = cohort(tmp_path, monkeypatch)
    path = root / "SWITCH_BARRIER.json"
    if isinstance(payload, str):
        path.write_text(payload)
    else:
        atomic(path, payload)
    calls = []
    monkeypatch.setattr(
        local_campaign.subprocess, "Popen", lambda *args, **kwargs: calls.append(args)
    )
    with pytest.raises(ValueError):
        local_campaign.launch_next(root)
    assert calls == []


def test_held_barrier_blocks_concurrent_launch_claims(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    root = cohort(tmp_path, monkeypatch)
    local_campaign.set_parallelism(root, 2, reason="Two slots")
    local_campaign.set_launch_barrier(root, True, reason="Drain before revision")
    calls = []
    monkeypatch.setattr(
        local_campaign.subprocess, "Popen", lambda *args, **kwargs: calls.append(args)
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(lambda _: local_campaign.launch_next(root), range(3)))
    assert all(r["held"] and not r["started"] for r in receipts)
    assert calls == []


@pytest.mark.parametrize("action, active", [("hold", True), ("unhold", False)])
def test_barrier_cli_uses_locked_scheduler_api(
    tmp_path, monkeypatch, capsys, action, active
):
    monkeypatch.setattr(latest, "load_profile", lambda: {})
    calls = []
    monkeypatch.setattr(
        local_campaign,
        "set_launch_barrier",
        lambda root, value, **kwargs: (
            calls.append((root, value, kwargs)) or {"held": value}
        ),
    )
    latest.main(
        [
            "campaign",
            action,
            "--output",
            str(tmp_path),
            "--reason",
            "Explicit revision boundary",
        ]
    )
    assert calls == [(tmp_path, active, {"reason": "Explicit revision boundary"})]
    assert json.loads(capsys.readouterr().out) == {"held": active}


def test_actor_approved_completion_with_native_false_is_retained_as_a_failed_episode(
    tmp_path, monkeypatch
):
    root = cohort(tmp_path, monkeypatch)
    plan = json.loads((root / "campaign.json").read_text())
    run = Path(plan["cohort"][0]["output"])
    run.mkdir(parents=True)
    atomic(
        run / "result.json",
        dict(
            native_success=False,
            early_stopped=True,
            reason="agent_approved_task_complete",
            agent_approved_task_complete=True,
            task_completion_review=dict(
                entire_task_complete=True,
                agent_approved_task_complete=True,
                native_success=False,
            ),
        ),
    )
    report = local_campaign.status(root)
    assert report["completed"] == 1 and report["native_successes"] == 0
    assert report["episodes"][0]["classification"] == "native_failure"


def test_single_launch_does_not_override_configured_codex_with_path(
    tmp_path, monkeypatch
):
    from event_trigger.launcher import latest

    monkeypatch.setattr(latest, "preflight", lambda plan: {})
    monkeypatch.setattr(
        latest,
        "freeze",
        lambda plan: (tmp_path, tmp_path / "source", tmp_path / "source"),
    )
    monkeypatch.setattr(latest.shutil, "which", lambda name: "/incorrect/path/codex")
    calls = []
    monkeypatch.setattr(
        latest.subprocess, "call", lambda command, **kwargs: calls.append(command) or 0
    )
    plan = dict(
        controller="codex",
        python="/configured/python",
        task="episode_alpha",
        seed=100012,
        episode_index=12,
    )
    assert latest.run(plan) == 0
    assert "--codex" not in calls[-1]
    assert latest.run(plan, codex="/explicit/codex") == 0
    assert calls[-1][calls[-1].index("--codex") + 1] == "/explicit/codex"
