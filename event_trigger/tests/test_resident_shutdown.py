"""Explicit idle-model shutdown never interrupts an unresolved episode."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from event_trigger.evaluation import resident_process
from event_trigger.launcher import latest, local_campaign
from event_trigger.launcher.local_channel import atomic


def recorded_lane(root, *, completed=True):
    generation = root / "generation_000"
    identity = dict(pid=12345, start_ticks="100", boot_id="fixture-boot")
    atomic(generation / "host.json", dict(process_identity=identity))
    atomic(generation / "job_000000/request.json", dict(argv=[]))
    if completed:
        atomic(
            generation / "job_000000/result.json",
            dict(returncode=0, worker_pid=identity["pid"]),
        )
    return generation, identity


def test_busy_lane_is_not_stopped(tmp_path, monkeypatch):
    generation, identity = recorded_lane(tmp_path, completed=False)
    monkeypatch.setattr(resident_process, "process_identity", lambda _: identity)
    monkeypatch.setattr(
        resident_process.AttachedProcess,
        "wait",
        lambda *a, **kw: pytest.fail("A busy job must not be waited or interrupted"),
    )
    outcome = resident_process.ResidentProcess(tmp_path, persistent=True).close_idle()
    assert outcome["status"] == "busy"
    assert not (generation / "STOP.json").exists()


@pytest.mark.parametrize(
    "current", [None, dict(pid=12345, start_ticks="101", boot_id="fixture-boot")]
)
def test_exited_or_recycled_pid_is_not_touched(tmp_path, monkeypatch, current):
    generation, _ = recorded_lane(tmp_path)
    monkeypatch.setattr(resident_process, "process_identity", lambda _: current)
    monkeypatch.setattr(
        os,
        "kill",
        lambda *a: pytest.fail("No signal may target an exited or reused PID"),
    )
    outcome = resident_process.ResidentProcess(tmp_path, persistent=True).close_idle()
    assert outcome["status"] == "already_exited"
    assert not (generation / "STOP.json").exists()


def test_timeout_keeps_graceful_request_without_force_kill(tmp_path, monkeypatch):
    generation, identity = recorded_lane(tmp_path)
    monkeypatch.setattr(resident_process, "process_identity", lambda _: identity)
    monkeypatch.setattr(
        os, "kill", lambda *a: pytest.fail("Timeout never authorizes a signal")
    )

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("synthetic resident cleanup", kwargs["timeout"])

    monkeypatch.setattr(resident_process.AttachedProcess, "wait", timeout)
    outcome = resident_process.ResidentProcess(tmp_path, persistent=True).close_idle(
        timeout=0.01
    )
    assert outcome["status"] == "timeout" and outcome["graceful_stop_requested"]
    assert (generation / "STOP.json").exists()
    assert len(list(tmp_path.glob("generation_*"))) == 1


def test_missing_launch_receipt_stays_unconfirmed(tmp_path):
    generation = tmp_path / "generation_000"
    generation.mkdir()
    outcome = resident_process.ResidentProcess(tmp_path, persistent=True).close_idle()
    assert outcome["status"] == "busy"
    assert not (generation / "STOP.json").exists()


def test_models_stop_holds_launches_and_preserves_busy_jobs(tmp_path, monkeypatch):
    atomic(tmp_path / "campaign.json", dict(schema="fixture", cohort=[]))
    generation, identity = recorded_lane(
        tmp_path / "resident_lanes/lane_000", completed=False
    )
    monkeypatch.setattr(resident_process, "process_identity", lambda _: identity)
    outcome = local_campaign.stop_models(tmp_path)
    assert outcome["held"] and outcome["barrier"]["active"]
    assert outcome["lanes"][0]["status"] == "busy"
    assert not outcome["forced_termination"]
    assert not (generation / "STOP.json").exists()
    assert local_campaign.launch_next(tmp_path)["held"]
    assert json.loads((tmp_path / "MODELS_STOP.json").read_text()) == outcome


def test_models_stop_cli_selects_the_explicit_close_path(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(latest, "load_profile", lambda: {})
    monkeypatch.setattr(
        local_campaign,
        "stop_models",
        lambda root, **kwargs: (
            calls.append((root, kwargs)) or dict(held=True, lanes=[])
        ),
    )
    latest.main(
        [
            "campaign",
            "models-stop",
            "--output",
            str(tmp_path),
            "--reason",
            "Release idle weights",
        ]
    )
    assert calls == [(tmp_path, dict(reason="Release idle weights"))]
    assert json.loads(capsys.readouterr().out)["held"]


def test_real_idle_worker_reconnects_and_closes_models_gracefully(tmp_path):
    script = r"""
import sys
from pathlib import Path
from types import SimpleNamespace
from event_trigger import bindings
from event_trigger.evaluation.resident_worker import serve
root=Path(sys.argv[1])
class Model:
    def __init__(self):
        self.conditioner=SimpleNamespace(close=lambda:(root/'weights_closed').write_text('closed'))
    def reset_episode(self,index): self.episode_index=index
    def finish_episode(self): pass
def execute(argv):
    pool=bindings._resident_models
    model=pool.acquire('fixed',Model); pool.reset(model,3); pool.release(model)
sys.exit(serve(root,execute=execute))
"""
    real_popen = subprocess.Popen
    children = []

    def popen(argv, **kwargs):
        child = real_popen(
            [
                sys.executable,
                "-u",
                "-B",
                "-c",
                script,
                argv[argv.index("--directory") + 1],
            ],
            **kwargs,
        )
        children.append(child)
        return child

    worker = resident_process.ResidentProcess(
        tmp_path / "lane", popen=popen, persistent=True, identity="fixed"
    )
    try:
        handle = worker.launch(
            [sys.executable, "-m", "event_trigger.cli", "synthetic"],
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ),
            log_path=tmp_path / "job.log",
        )
        assert handle.wait(timeout=30) == 0
        assert resident_process.process_identity(handle.pid) is not None
        reconnect = resident_process.ResidentProcess(tmp_path / "lane", persistent=True)
        assert reconnect.close_idle(timeout=30)["status"] == "closed"
        assert (handle.job.parent / "weights_closed").read_text() == "closed"
        assert reconnect.close_idle()["status"] == "already_exited"
        assert len(list((tmp_path / "lane").glob("generation_*"))) == 1
    finally:
        worker.close()
        for child in children:
            child.wait(timeout=30)
