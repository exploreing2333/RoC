"""Real resident IPC, synthetic models/scenes only; no model client or GPU work."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from event_trigger.evaluation.resident_process import ResidentProcess, process_identity
from event_trigger.launcher import local_campaign
from event_trigger.launcher.local_channel import atomic
from event_trigger.launcher.local_host import install_cancellation_guard


@pytest.mark.parametrize("provided", [False, True])
def test_resident_codex_launch_preserves_external_auth_selection(
    tmp_path, monkeypatch, provided
):
    """Exercise the serialized campaign plan and host entry together, without credentials/models."""
    from event_trigger.launcher import local_host_entry, codex_host, latest
    from event_trigger.evaluation import resident_process

    plan = campaign(tmp_path)
    config = json.loads(Path(plan["config"]).read_text())
    auth = tmp_path / "operator-credentials.json"
    if provided:
        config["agent"]["auth_file"] = str(auth)
    atomic(Path(plan["config"]), config)
    plan.update(controller="codex", decision_mode="single")
    captured = {}

    class Pool:
        def __init__(self, *args, **kwargs):
            pass

        def launch(self, argv, **kwargs):
            captured["plan"] = argv[-1]
            return SimpleNamespace(pid=os.getpid(), job=tmp_path / "synthetic-job")

    monkeypatch.setattr(resident_process, "ResidentProcess", Pool)
    local_campaign._launch_resident(tmp_path, plan, plan["cohort"][0], [], 2)
    launch = json.loads(captured["plan"])
    assert ("auth_file" in launch) == provided
    output = Path(launch["output"])
    output.mkdir(parents=True)
    monkeypatch.setattr(latest, "preflight", lambda value: {"ok": True})
    monkeypatch.setattr(
        latest, "freeze", lambda value: (output, Path(plan["framework_source"]), None)
    )
    monkeypatch.setenv("EVENT_TRIGGER_ACTIVE_RUN", "prior-context")
    monkeypatch.setattr(
        codex_host, "main", lambda args: captured.update(host_args=args) or 0
    )
    assert local_host_entry.resident_episode([captured["plan"]]) == 0
    args = captured["host_args"]
    assert ("--auth-file" in args) == provided
    if provided:
        assert args[args.index("--auth-file") + 1] == str(auth.resolve())
    assert args[args.index("--seed") + 1] == str(plan["cohort"][0]["seed"])
    assert (
        not auth.exists()
    )  # No credential content is read, copied or created by forwarding.


SYNTHETIC_WORKER = r"""
import json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from event_trigger import bindings
from event_trigger.engine import episode_tools as adapter
from event_trigger.evaluation.resident_worker import serve
class Model:
    def __init__(self):
        self.history=[]; self.pending_actions=[]; self._progress_futures={}
        self.conditioner=SimpleNamespace(close=lambda:None)
    def reset_episode(self,index):
        self.finish_episode(); self.history.clear(); self.pending_actions.clear()
        self.episode_index=index; self.step_count=self.inference_count=0
    def finish_episode(self):
        for future in self._progress_futures.values(): future()
        self._progress_futures.clear()
def execute(argv):
    plan=json.loads(argv[0]); out=Path(plan['output']); out.mkdir()
    if (out.parent.parent/'BLOCK.json').exists():
        while not (out.parent.parent/'UNBLOCK.json').exists(): time.sleep(.05)
    if plan['episode_index']==99: raise RuntimeError('known synthetic failure')
    pool=bindings._resident_models; model=pool.acquire('synthetic',Model)
    if plan['episode_index']==98: return 0  # Broken cleanup must retire, too.
    pool.reset(model,plan['episode_index'])
    assert not model.history and not model.pending_actions and not model._progress_futures
    assert bindings._settings is None and 'OLD_EPISODE' not in os.environ
    assert 'old-episode-path' not in sys.path and adapter.DEFAULT_CHECKPOINT != 'old-checkpoint'
    sample=[random.random(),float(np.random.random())]
    model.history.append(str(out)); model.pending_actions.append('old action')
    model._progress_futures[1]=lambda:None; model._task_env=object()
    bindings._settings={'old':str(out)}; os.environ['OLD_EPISODE']=str(out)
    sys.path.insert(0,'old-episode-path'); adapter.DEFAULT_CHECKPOINT='old-checkpoint'
    (out/'result.json').write_text(json.dumps(dict(native_success=True,index=model.episode_index,
        pid=os.getpid(),sample=sample,old_history=[])))
    pool.release(model)
sys.exit(serve(Path(sys.argv[1]),execute=execute))
"""


def synthetic_processes(monkeypatch):
    real_popen = subprocess.Popen
    children = []
    source = str(Path(__file__).resolve().parents[1] / "src")

    def popen(argv, **kwargs):
        kwargs["env"] = dict(kwargs["env"], PYTHONPATH=source)
        child = real_popen(
            [
                sys.executable,
                "-u",
                "-B",
                "-c",
                SYNTHETIC_WORKER,
                argv[argv.index("--directory") + 1],
            ],
            **kwargs,
        )
        children.append(child)
        return child

    # The actual campaign seam still uses ResidentProcess and its real spool.
    from event_trigger.evaluation import resident_process

    real_class = resident_process.ResidentProcess
    monkeypatch.setattr(
        resident_process,
        "ResidentProcess",
        lambda *args, **kwargs: real_class(*args, **dict(kwargs, popen=popen)),
    )
    return children


def campaign(root, indexes=(3, 10, 17, 25)):
    release = root / "release"
    (release / "framework_source").mkdir(parents=True)
    (release / "launcher_source").mkdir()
    (release / "marker").write_text("frozen synthetic source")
    atomic(
        release / "source_snapshot.json",
        dict(
            files={
                "marker": hashlib.sha256((release / "marker").read_bytes()).hexdigest()
            }
        ),
    )
    atomic(
        release / "config.json", dict(agent=dict(model="gpt-6.1-sol", effort="xhigh"))
    )
    plan = dict(
        schema="synthetic.local_campaign",
        release=str(release),
        framework_source=str(release / "framework_source"),
        launcher_source=str(release / "launcher_source"),
        python=sys.executable,
        config=str(release / "config.json"),
        config_sha256=hashlib.sha256(
            (release / "config.json").read_bytes()
        ).hexdigest(),
        release_snapshot_sha256=hashlib.sha256(
            (release / "source_snapshot.json").read_bytes()
        ).hexdigest(),
        decision_mode="delegated_v2",
        resident_models=True,
        max_parallel_hosts=2,
        task="synthetic",
        cohort=[
            dict(
                seed=1000 + i,
                episode_index=index,
                output=str(root / "runs" / f"episode_{i}"),
            )
            for i, index in enumerate(indexes)
        ],
    )
    atomic(root / "campaign.json", plan)
    return plan


def await_job(receipt):
    from event_trigger.evaluation.resident_process import AttachedProcess, EpisodeHandle

    return EpisodeHandle(
        AttachedProcess(receipt["process_identity"]), receipt["resident_job"]
    ).wait(timeout=30)


def test_resident_lane_keeps_the_selected_event_transport(tmp_path, monkeypatch):
    children = synthetic_processes(monkeypatch)
    plan = campaign(tmp_path, indexes=(3,))
    plan.update(controller="codex", decision_mode="single")
    atomic(tmp_path / "campaign.json", plan)
    try:
        receipt = local_campaign.launch_next(tmp_path)
        assert await_job(receipt) == 0
        launch = json.loads(receipt["command"][-1])
        assert launch["controller"] == "codex"
        host = json.loads(
            (Path(receipt["resident_job"]).parent / "host.json").read_text()
        )
        assert host["identity"]["controller"] == "codex"
    finally:
        close_lanes(tmp_path, children)


def close_lanes(root, children):
    for host in root.glob("resident_lanes/lane_*/generation_*/host.json"):
        atomic(host.parent / "STOP.json", {})
    for child in children:
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=10)


def test_campaign_two_lanes_two_jobs_reconnect_reset_globals_and_rng(
    tmp_path, monkeypatch
):
    children = synthetic_processes(monkeypatch)
    plan = campaign(tmp_path)
    try:
        atomic(tmp_path / "BLOCK.json", {})
        first = local_campaign.launch_next(tmp_path)
        second = local_campaign.launch_next(tmp_path)
        assert first["pid"] != second["pid"]
        assert not local_campaign.launch_next(tmp_path)["started"]
        atomic(tmp_path / "UNBLOCK.json", {})
        assert await_job(first) == await_job(second) == 0
        assert not local_campaign._live_hosts(
            tmp_path
        )  # Models remain alive but lanes are idle.
        third = local_campaign.launch_next(tmp_path)
        assert await_job(third) == 0
        # Lane zero is idle again; reserve it as busy to exercise lane one's reuse.
        with monkeypatch.context() as patch:
            patch.setattr(
                local_campaign, "_live_hosts", lambda _: [dict(third, resident_lane=0)]
            )
            fourth = local_campaign.launch_next(tmp_path)
        assert await_job(fourth) == 0
        assert first["pid"] == third["pid"] and second["pid"] == fourth["pid"]
        for a, b in ((first, third), (second, fourth)):
            one = json.loads((Path(a["output"]) / "result.json").read_text())
            two = json.loads((Path(b["output"]) / "result.json").read_text())
            assert one["sample"] == two["sample"]
            assert two["old_history"] == []
            lifecycle = json.loads(
                (Path(b["resident_job"]) / "result.json").read_text()
            )["model_lifecycle"]
            assert lifecycle["weights_reused"] and lifecycle["model_load_count"] == 1
            assert lifecycle["reset_count"] == 2
        assert [
            json.loads((Path(r["output"]) / "result.json").read_text())["index"]
            for r in plan["cohort"]
        ] == [3, 10, 17, 25]
    finally:
        close_lanes(tmp_path, children)


@pytest.mark.parametrize("bad_index", [98, 99])
def test_known_failure_retires_lane_before_next_job(tmp_path, monkeypatch, bad_index):
    children = synthetic_processes(monkeypatch)
    campaign(tmp_path, indexes=(bad_index, 17))
    try:
        failed = local_campaign.launch_next(tmp_path)
        assert await_job(failed) == 1
        assert (
            local_campaign.status(tmp_path)["episodes"][0]["classification"]
            == "infrastructure_incomplete"
        )
        following = local_campaign.launch_next(tmp_path)
        assert await_job(following) == 0
        assert following["pid"] != failed["pid"]
    finally:
        close_lanes(tmp_path, children)


def test_generation_identity_change_retires_idle_host(tmp_path, monkeypatch):
    children = synthetic_processes(monkeypatch)
    campaign(tmp_path, indexes=(3, 17))
    try:
        first = local_campaign.launch_next(tmp_path)
        assert await_job(first) == 0
        path = tmp_path / "campaign.json"
        plan = json.loads(path.read_text())
        plan["decision_mode"] = "single"
        atomic(path, plan)
        second = local_campaign.launch_next(tmp_path)
        assert await_job(second) == 0
        assert second["pid"] != first["pid"]
        assert process_identity(first["pid"]) is None
    finally:
        close_lanes(tmp_path, children)


def test_uncertain_launch_is_not_retried(tmp_path):
    (tmp_path / "generation_000").mkdir()
    worker = ResidentProcess(tmp_path, persistent=True, identity="fixed")
    with pytest.raises(RuntimeError, match="uncertain launch"):
        worker.launch(
            [sys.executable, "-m", "event_trigger.cli", "unused"],
            cwd=tmp_path,
            env=dict(os.environ),
            log_path=tmp_path / "log",
        )


def test_pid_reuse_never_signals_another_process(monkeypatch):
    from event_trigger.evaluation import resident_process

    identity = dict(pid=123, start_ticks="1", boot_id="boot")
    attached = resident_process.AttachedProcess(identity)
    monkeypatch.setattr(
        resident_process, "process_identity", lambda _: dict(identity, start_ticks="2")
    )
    monkeypatch.setattr(
        os, "kill", lambda *args: pytest.fail("A recycled PID must never be signaled")
    )
    assert attached.poll() == 1
    attached.terminate()


def test_unacknowledged_job_is_not_resubmitted(tmp_path):
    root = tmp_path / "generation_000"
    root.mkdir()
    atomic(
        root / "host.json",
        dict(
            process_identity=process_identity(os.getpid()),
            identity="same",
            executor=None,
        ),
    )
    (root / "job_000000").mkdir()  # No request/result receipt: dispatch is unknown.
    worker = ResidentProcess(tmp_path, persistent=True, identity="same")
    with pytest.raises(RuntimeError, match="overlapping"):
        worker.launch(
            [sys.executable, "-m", "event_trigger.cli", "unused"],
            cwd=tmp_path,
            env=dict(os.environ),
            log_path=tmp_path / "log",
        )
    assert len(list(root.glob("job_*"))) == 1


def test_reset_verifies_cursors_state_and_post_reset_activation():
    from event_trigger.model_lifecycle import ResidentModels

    activations = []
    model = SimpleNamespace(
        conditioner=SimpleNamespace(
            close=lambda: None,
            enable_etg_language_gate=lambda: (
                activations.append("provider_ack")
                or dict(mode="etg_first", numeric_stride=2, scheduled_language=False)
            ),
        ),
        progress_stride=2,
        pending_actions=[],
        _progress_futures={},
        episode_index=-1,
        step_count=0,
        inference_count=0,
        finish_episode=lambda: None,
    )
    model.reset_episode = lambda index: setattr(model, "episode_index", index)
    pool = ResidentModels()
    try:
        for index in (3, 17):
            pool.acquire("same", lambda: model)
            pool.reset(model, index)
            pool.release(model)
        assert activations == ["provider_ack", "provider_ack"]
        assert pool.receipt["post_reset_language_generation"]["numeric_stride"] == 2
        pool.acquire("same", lambda: model)
        model.pending_actions.append("stale")
        with pytest.raises(RuntimeError, match="retained episode state"):
            pool.reset(model, 25)
    finally:
        pool.close()


def test_receipt_destination_and_episode_index_are_not_weight_identity(monkeypatch):
    from event_trigger import bindings
    from event_trigger.model_lifecycle import ResidentModels

    pool = ResidentModels()
    model = SimpleNamespace(
        finish_episode=lambda: None, conditioner=SimpleNamespace(close=lambda: None)
    )
    calls = []
    monkeypatch.setattr(bindings, "_resident_models", pool)
    monkeypatch.setattr(bindings, "_settings", None)
    monkeypatch.setattr(
        bindings, "_create_system0", lambda *args: calls.append(args) or model
    )
    settings = dict(
        system0=dict(
            factory="fixture:model",
            options=dict(provider_receipt_path="/first/receipt"),
        ),
        system05=dict(factory="fixture:conditioner"),
        environment=dict(factory="fixture:environment"),
    )
    try:
        bindings.configure(settings)
        assert bindings.create_system0(dict(episode_index_offset=3)) is model
        pool.release(model)
        settings["system0"]["options"]["provider_receipt_path"] = "/second/receipt"
        assert bindings.create_system0(dict(episode_index_offset=17)) is model
        assert len(calls) == 1
        pool.release(model)
    finally:
        pool.close()


def test_resident_local_entry_stays_in_process(tmp_path, monkeypatch):
    from event_trigger.launcher import latest, local_host_entry

    root = tmp_path / "episode"
    source = tmp_path / "source"
    root.mkdir()
    source.mkdir()
    plan = dict(
        framework_root=str(source),
        output=str(root),
        task="synthetic",
        seed=10,
        episode_index=17,
    )
    monkeypatch.setattr(latest, "preflight", lambda _: dict(ok=True))
    monkeypatch.setattr(latest, "freeze", lambda _: (root, source, source))
    calls = []
    monkeypatch.setattr(local_host_entry, "main", lambda argv: calls.append(argv) or 0)
    monkeypatch.setattr(
        subprocess,
        "call",
        lambda *a, **kw: pytest.fail("Must not launch another model host"),
    )
    monkeypatch.setenv("EVENT_TRIGGER_ACTIVE_RUN", "before")
    assert local_host_entry.resident_episode([json.dumps(plan)]) == 0
    assert calls[0][calls[0].index("--episode-index") + 1] == "17"


def test_plan_without_resident_switch_keeps_original_route(tmp_path, monkeypatch):
    plan = campaign(tmp_path, indexes=(3,))
    del plan["resident_models"]
    atomic(tmp_path / "campaign.json", plan)
    calls = []
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda argv, **kwargs: calls.append(argv) or SimpleNamespace(pid=987654321),
    )
    receipt = local_campaign.launch_next(tmp_path)
    assert receipt["started"] and "resident_job" not in receipt
    assert "--episode-index" in calls[0]


@pytest.mark.parametrize("configured,expected", [(None, True), (False, False)])
def test_new_campaign_pins_explicit_resident_default(
    tmp_path, monkeypatch, configured, expected
):
    from event_trigger.launcher import latest

    deployment = tmp_path / "deployment.json"
    settings = dict(agent=dict(model="gpt-6.1-sol", effort="xhigh"))
    if configured is not None:
        settings["resident_models"] = configured
    atomic(deployment, settings)

    def freeze(plan):
        root = Path(plan["output"])
        root.mkdir(parents=True)
        atomic(root / "config.json", settings)
        atomic(root / "source_snapshot.json", dict(files={}))
        return root, root / "framework_source", root / "launcher_source"

    monkeypatch.setattr(latest, "freeze", freeze)
    config = dict(
        framework_root=str(tmp_path / "source"),
        deployment_config=str(deployment),
        output_root=str(tmp_path),
        task="synthetic",
        seed=0,
        episode_index=0,
        controller="local",
        python=sys.executable,
    )
    root = tmp_path / "campaign"
    local_campaign.initialize(config, root, count=1)
    assert (
        json.loads((root / "campaign.json").read_text())["resident_models"] is expected
    )


@pytest.mark.parametrize("dispatch", ["policy", "eef", "return_initial_joints"])
def test_cancel_after_ack_records_it_and_prevents_next_dispatch(tmp_path, dispatch):
    records = []
    task = SimpleNamespace(take_action_cnt=0)

    def execute(*args, **kwargs):
        task.take_action_cnt += 1
        atomic(tmp_path / "cancel_requested.json", dict(reason="explicit user stop"))
        return "ack"

    task.take_action = execute
    controller = SimpleNamespace(execute=execute)
    session = SimpleNamespace(
        task=task,
        native=SimpleNamespace(controller=controller),
        model=None,
        setup=lambda: "ready",
    )
    install_cancellation_guard(session, tmp_path)
    session.setup()
    operation = task.take_action if dispatch == "policy" else controller.execute
    records.append(operation())  # The in-flight ACK completes and can be recorded.
    with pytest.raises(KeyboardInterrupt, match="next native command"):
        operation()
    assert records == ["ack"] and task.take_action_cnt == 1


def test_loaded_model_receipt_is_published_on_reused_lease(tmp_path, monkeypatch):
    from event_trigger import bindings

    monkeypatch.setattr(
        bindings,
        "_resident_models",
        SimpleNamespace(
            receipt=dict(
                weights_reused=True,
                model_load_count=1,
                reset_count=2,
                episode_index=17,
                post_reset_language_generation=dict(
                    mode="etg_first", numeric_stride=2, scheduled_language=False
                ),
            )
        ),
    )
    model = SimpleNamespace(
        standalone_provider_receipt=dict(model_class="actual-cached-class")
    )
    session = SimpleNamespace(
        model=model,
        episode_index=17,
        setup=lambda: "ready",
        task=SimpleNamespace(take_action=lambda: None),
        native=SimpleNamespace(controller=SimpleNamespace(execute=lambda: None)),
    )
    install_cancellation_guard(session, tmp_path)
    session.setup()
    receipt = json.loads((tmp_path / "loaded_model_receipt.json").read_text())
    assert receipt["model_class"] == "actual-cached-class"
    assert (
        receipt["episode_index"] == 17 and receipt["model_lifecycle"]["weights_reused"]
    )
