"""Evaluate a fixed cohort with frozen code, per-episode isolation and cost reporting.

This host driver completes every selected episode unless explicitly canceled or
infrastructure cleanup fails. It never shares episode evidence between actors.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from .cohort import CohortProcesses


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def load_plan(path):
    """Resolve parent configuration without importing factories or reading auth."""
    path = Path(path).resolve()
    plan = read_json(path)

    def resolve(value):
        p = Path(value).expanduser()
        return str((path.parent / p).resolve())

    plan.setdefault("source_root", str(Path(__file__).resolve().parents[3]))
    for key in ("source_root",):
        plan[key] = resolve(plan[key])
    if not isinstance(plan.get("task"), str) or not plan["task"].strip():
        raise ValueError("task is required")
    cohort = plan["cohort"]
    plan["cohort"] = read_json(resolve(cohort)) if isinstance(cohort, str) else cohort
    count = plan.get("expected_count", len(plan["cohort"]))
    if type(count) is not int or count < 1 or len(plan["cohort"]) != count:
        raise ValueError("cohort size differs from expected_count")
    seeds = []
    for row in plan["cohort"]:
        if any(
            type(row.get(key)) is not int or row[key] < 0
            for key in ("seed", "episode_index")
        ):
            raise ValueError(
                "Each seed and episode_index must be a non-negative integer"
            )
        seeds.append(row["seed"])
    if len(set(seeds)) != count:
        raise ValueError("The fixed cohort requires unique seeds")
    CohortProcesses(seeds)
    workers = plan["workers"]
    if not isinstance(workers, list) or not workers:
        raise ValueError("At least one worker configuration is required")
    for worker in workers:
        worker["config"] = resolve(worker["config"])
        read_json(worker["config"])
        if "cuda_visible_devices" in worker and not isinstance(
            worker["cuda_visible_devices"], str
        ):
            raise ValueError("cuda_visible_devices must be a string")
    plan["python"] = resolve(plan.get("python", sys.executable))
    plan["codex"] = resolve(plan.get("codex", "/usr/local/bin/codex"))
    if plan.get("auth_file"):
        plan["auth_file"] = resolve(
            plan["auth_file"]
        )  # Path only; never read/copy authentication.
    plan["watch_video"] = plan.get("watch_video", True)
    if type(plan["watch_video"]) is not bool:
        raise ValueError("watch_video must be boolean")
    plan.setdefault("resident_models", True)
    if type(plan["resident_models"]) is not bool:
        raise ValueError("resident_models must be boolean")
    for key, default in (
        ("cleanup_timeout_seconds", 15),
        ("poll_interval_seconds", 0.2),
    ):
        value = plan.setdefault(key, default)
        if type(value) not in (int, float) or not 0 < value < 60:
            raise ValueError(
                "Polling and cleanup intervals must be positive and under60 seconds"
            )
    if not (Path(plan["source_root"]) / "docs/PACKAGE_CONTENTS.json").is_file():
        raise ValueError("source_root must contain the framework package manifest")
    return plan


def freeze(plan, batch):
    """Copy one verified source/config/cohort snapshot; never reuse a batch."""
    batch.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "runs", "runtime", "provenance"):
        (batch / name).mkdir()
    root = Path(plan["source_root"])
    source = batch / "provenance/project"
    manifest_bytes = (root / "docs/PACKAGE_CONTENTS.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    records, seen = [], set()
    for item in manifest["files"]:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in seen:
            raise ValueError("Invalid or duplicate package path")
        seen.add(str(relative))
        origin = (root / relative).resolve()
        if root.resolve() not in origin.parents:
            raise ValueError("Package path escapes source_root")
        content = origin.read_bytes()
        if digest(content) != item["sha256"]:
            raise ValueError("Source hash differs from the frozen package manifest")
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        if digest(destination.read_bytes()) != item["sha256"]:
            raise ValueError("Copied source hash mismatch")
        records.append(dict(path=str(relative), sha256=item["sha256"]))
    (source / "docs").mkdir(exist_ok=True)
    (source / "docs/PACKAGE_CONTENTS.json").write_bytes(manifest_bytes)
    configs = batch / "provenance/config"
    configs.mkdir()
    config_records = []
    for index, worker in enumerate(plan["workers"]):
        content = Path(worker["config"]).read_bytes()
        json.loads(content)
        name = "worker%d.json" % index
        (configs / name).write_bytes(content)
        config_records.append(dict(path=name, sha256=digest(content)))
    atomic_json(
        batch / "provenance/FREEZE.json",
        dict(
            files=records,
            manifest_sha256=digest(manifest_bytes),
            combined_sha256=digest(json.dumps(records, sort_keys=True).encode()),
            same_resource_set_for_all_episodes=True,
            no_other_episode_inputs=True,
        ),
    )
    atomic_json(batch / "provenance/CONFIGS.json", config_records)
    # Freeze the parent driver too. Driver state and other episodes never reach actors.
    driver_records = []
    driver_dir = batch / "provenance/evaluation_driver"
    driver_dir.mkdir()
    for name in (
        "__init__.py",
        "campaign.py",
        "cohort.py",
        "resident_process.py",
        "resident_worker.py",
    ):
        content = Path(__file__).with_name(name).read_bytes()
        (driver_dir / name).write_bytes(content)
        driver_records.append(dict(path=name, sha256=digest(content)))
    atomic_json(batch / "provenance/DRIVER_FREEZE.json", driver_records)
    atomic_json(batch / "PLAN.json", plan)
    atomic_json(batch / "SEEDS.json", plan["cohort"])


def native_outcome(result, returncode):
    """An interrupted/host-incomplete false is not a scored native failure."""
    if not isinstance(result, dict):
        return None, "missing_native_result"
    value = result.get("native_success")
    terminal = (
        value is True
        and result.get("terminated") is True
        or value is False
        and result.get("truncated") is True
    )
    if terminal:
        # Actual native termination/budget exhaustion survives a later host
        # cleanup exception. Keep infrastructure diagnostics separate from wins.
        error = (
            "host_exception_incomplete"
            if result.get("reason") == "host_exception_incomplete"
            else "cli_exit_after_native_terminal"
            if returncode != 0
            else None
        )
        return value, error
    if returncode != 0:
        return None, "cli_exit_incomplete"
    if result.get("reason") == "host_exception_incomplete":
        return None, "host_exception_incomplete"
    if type(value) is not bool:
        return None, "invalid_native_result"
    return value, None


class Campaign:
    """Shared parent driver state and owned processes; injectable launcher for tests."""

    def __init__(self, plan, batch, *, popen=None):
        self.plan = deepcopy(plan)
        self.batch = Path(batch).resolve()
        self.popen = subprocess.Popen if popen is None else popen
        self.gate = CohortProcesses([str(r["seed"]) for r in plan["cohort"]])
        self.lock = threading.Lock()
        self.cancel_requested = threading.Event()
        self.resident_workers = {}
        self.state = {
            str(r["seed"]): dict(seed=r["seed"], episode_index=r["episode_index"])
            for r in plan["cohort"]
        }

    def request_cancel(self):
        # Signal handlers only set an event; never acquire a possibly held lock.
        self.cancel_requested.set()

    def publish(self, key=None, **metadata):
        with self.lock:
            if key is not None:
                self.state[key].update(metadata)
            snapshot = self.gate.snapshot()  # Fetch under the state publication lock.
            for episode_id, disposition in snapshot["episodes"].items():
                self.state[episode_id].update(disposition)
                row = self.state[episode_id]
                if row["status"] in ("cancel_requested", "canceled", "not_started"):
                    row["censor_reason"] = snapshot["stop_reason"] or "driver_cleanup"
                elif row["status"] == "incomplete":
                    row["censor_reason"] = "infrastructure_incomplete"
            value = dict(
                updated_at=datetime.now(timezone.utc).isoformat(),
                count=len(self.state),
                workers=len(self.plan["workers"]),
                episodes=self.state,
                gate=snapshot,
            )
            atomic_json(self.batch / "CAMPAIGN_STATE.json", value)
            if snapshot["stopped"]:
                atomic_json(
                    self.batch / "STOP.json", dict(reason=snapshot["stop_reason"])
                )
            from event_trigger.reporting import publish_batch_tokens

            publish_batch_tokens(self.batch)

    def read_result(self, output):
        for relative in ("result.json", "episode/result.json"):
            path = output / relative
            if path.is_file():
                try:
                    return read_json(path)
                except (OSError, ValueError):
                    continue
        return None

    def run_episode(self, worker_index, row):
        key = str(row["seed"])
        name = "episode_s%d_e%d" % (row["seed"], row["episode_index"])
        output, jail = self.batch / "runs" / name, self.batch / "runtime" / name
        source = self.batch / "provenance/project"
        worker = self.plan["workers"][worker_index]
        env = dict(
            os.environ,
            PYTHONPATH=str(source / "src"),
            PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        if "cuda_visible_devices" in worker:
            env["CUDA_VISIBLE_DEVICES"] = worker["cuda_visible_devices"]
        argv = [
            self.plan["python"],
            "-u",
            "-B",
            "-m",
            "event_trigger.cli",
            "run",
            "--config",
            str(self.batch / "provenance/config" / ("worker%d.json" % worker_index)),
            "--task",
            self.plan["task"],
            "--seed",
            key,
            "--episode-index",
            str(row["episode_index"]),
            "--output",
            str(output),
            "--jail",
            str(jail),
            "--codex",
            self.plan["codex"],
            "--no-live-video",
        ]
        if self.plan.get("auth_file"):
            argv.extend(["--auth-file", self.plan["auth_file"]])
        proc = None
        started = time.monotonic()
        cleanup_ok = True
        self.publish(key, worker=worker_index, run=str(output), jail=str(jail))
        with ExitStack() as streams:
            try:
                log = streams.enter_context(
                    (self.batch / "logs" / (name + ".log")).open("x")
                )
                resident = self.resident_workers.get(worker_index)
                proc = self.gate.start(
                    key,
                    lambda: (
                        resident.launch(
                            argv,
                            cwd=source,
                            env=env,
                            log_path=self.batch / "logs" / (name + ".log"),
                        )
                        if resident is not None
                        else self.popen(
                            argv,
                            cwd=source,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    ),
                )
                if proc is None:
                    self.publish()
                    return True
                watcher = None
                if self.plan["watch_video"]:
                    video_log = streams.enter_context(
                        (self.batch / "logs" / (name + "_video.log")).open("x")
                    )
                    watcher = self.gate.start_watcher(
                        key,
                        lambda: self.popen(
                            [
                                self.plan["python"],
                                "-B",
                                "-m",
                                "event_trigger.cli",
                                "video",
                                "--episode",
                                str(output),
                                "--watch",
                            ],
                            cwd=source,
                            env=env,
                            stdout=video_log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        ),
                    )
                self.publish(
                    key,
                    pid=proc.pid,
                    video_pid=watcher.pid if watcher else None,
                    worker=worker_index,
                    run=str(output),
                    jail=str(jail),
                )
                while proc.poll() is None:
                    if self.cancel_requested.is_set():
                        self.gate.cancel("user_cancel")
                        self.publish()
                    if (
                        self.gate.snapshot()["episodes"][key]["status"]
                        == "cancel_requested"
                    ):
                        break
                    self.cancel_requested.wait(self.plan["poll_interval_seconds"])
                disposition = self.gate.snapshot()["episodes"][key]
                if disposition["status"] == "running":
                    code = proc.wait(timeout=self.plan["cleanup_timeout_seconds"])
                    result = self.read_result(output)
                    native, error = native_outcome(result, code)
                    self.gate.record_result(
                        key, native
                    )  # Before any other postprocessing.
                    self.publish(
                        key, result=result, returncode=code, infrastructure_error=error
                    )
                    if resident is not None and (proc.job / "result.json").exists():
                        receipt = read_json(proc.job / "result.json")
                        self.publish(
                            key,
                            model_lifecycle=receipt.get("model_lifecycle"),
                            resident_worker_pid=receipt["worker_pid"],
                        )
            except Exception as error:
                if self.gate.snapshot()["episodes"][key]["status"] in (
                    "pending",
                    "running",
                ):
                    self.gate.record_result(key, None)
                # Store exception type only; argv/env/exception messages can contain secrets.
                self.publish(key, infrastructure_error=type(error).__name__)
            finally:
                if proc is not None:
                    try:
                        self.gate.cleanup(
                            key, timeout=self.plan["cleanup_timeout_seconds"]
                        )
                    except subprocess.TimeoutExpired:
                        cleanup_ok = False
                        self.gate.cancel("cleanup_timeout")
                        self.publish(
                            key, cleanup_pending=True, cleanup_error="SIGTERM_timeout"
                        )
                    self.publish(
                        key,
                        result=self.read_result(output),
                        returncode=proc.poll(),
                        elapsed_seconds=time.monotonic() - started,
                    )
        return cleanup_ok

    def worker(self, index):
        if self.plan.get("resident_models", True):
            from .resident_process import ResidentProcess

            self.resident_workers[index] = ResidentProcess(
                self.batch / "workers" / ("worker%d" % index), popen=self.popen
            )
        try:
            return self._worker_episodes(index)
        finally:
            resident = self.resident_workers.pop(index, None)
            if resident is not None:
                resident.close(timeout=self.plan["cleanup_timeout_seconds"])

    def _worker_episodes(self, index):
        for row in self.plan["cohort"][index :: len(self.plan["workers"])]:
            if self.cancel_requested.is_set():
                self.gate.cancel("user_cancel")
                self.publish()
            if self.gate.snapshot()["stopped"]:
                break
            if not self.run_episode(index, row):
                break  # Never reuse resources whose owned process did not exit.

    def run(self):
        freeze(self.plan, self.batch)
        atomic_json(self.batch / "CAMPAIGN_PID.json", dict(pid=os.getpid()))
        self.publish()
        with ThreadPoolExecutor(max_workers=len(self.plan["workers"])) as pool:
            pending = {
                pool.submit(self.worker, index)
                for index in range(len(self.plan["workers"]))
            }
            last_publish = time.monotonic()
            while pending:
                done, pending = wait(
                    pending, timeout=self.plan["poll_interval_seconds"]
                )
                if time.monotonic() - last_publish >= 15:
                    self.publish()
                    last_publish = time.monotonic()
                if self.cancel_requested.is_set():
                    self.gate.cancel("user_cancel")
                    self.publish()
                for future in done:
                    try:
                        future.result()
                    except Exception:
                        self.gate.cancel("driver_error")
                        self.publish()
        self.publish()
        with self.lock:
            episodes = deepcopy(self.state)
            snapshot = self.gate.snapshot()
        successes = [
            key for key, row in episodes.items() if row["native_success"] is True
        ]
        failures = [
            key for key, row in episodes.items() if row["native_success"] is False
        ]
        incomplete = [
            key for key, row in episodes.items() if row["status"] == "incomplete"
        ]
        infrastructure_errors = [
            key
            for key, row in episodes.items()
            if row.get("infrastructure_error")
            and row["status"] in ("finished", "incomplete")
        ]
        censored = [key for key, row in episodes.items() if row["censored"]]
        cleanup_pending = [
            key for key, row in episodes.items() if row.get("cleanup_pending")
        ]
        completed = len(successes) + len(failures)
        total = len(episodes)
        code = (
            130
            if snapshot["stop_reason"] == "user_cancel"
            else 3
            if incomplete
            or infrastructure_errors
            or cleanup_pending
            or snapshot["stop_reason"] == "driver_error"
            else 0
        )
        report = dict(
            episodes=episodes,
            gate=snapshot,
            total=total,
            native_successes=len(successes),
            native_failures=len(failures),
            completed_native=completed,
            censored_ids=censored,
            success_ids=successes,
            failure_ids=failures,
            infrastructure_incomplete_ids=incomplete,
            infrastructure_error_ids=infrastructure_errors,
            canceled_ids=[
                k
                for k, r in episodes.items()
                if r["status"] in ("cancel_requested", "canceled")
            ],
            not_started_ids=[
                k for k, r in episodes.items() if r["status"] == "not_started"
            ],
            user_canceled_ids=[
                k
                for k, r in episodes.items()
                if r.get("censor_reason") == "user_cancel"
            ],
            cleanup_pending_ids=cleanup_pending,
            native_success_rate=len(successes) / total if completed == total else None,
            observed_native_success_rate=len(successes) / completed
            if completed
            else None,
            exit_status=code,
            artifacts_preserved=True,
        )
        atomic_json(self.batch / "RESULT.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, help="Campaign JSON; paths resolve relative to this file"
    )
    parser.add_argument(
        "--batch",
        type=Path,
        help="New output directory; existing batches are never reused",
    )
    parser.add_argument(
        "--check-code",
        action="store_true",
        help="Syntax/config check only; no process or batch creation",
    )
    args = parser.parse_args(argv)
    try:
        if args.check_code:
            import ast

            files = list(Path(__file__).parent.glob("*.py"))
            for path in files:
                ast.parse(path.read_text(), filename=str(path))
            if args.plan:
                load_plan(args.plan)
            print(
                json.dumps(dict(event="campaign_code_checked", python_files=len(files)))
            )
            return 0
        if not args.plan or not args.batch:
            parser.error("--plan and --batch are required for execution")
        campaign = Campaign(load_plan(args.plan), args.batch)
        previous = {
            sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            for sig in previous:
                signal.signal(sig, lambda signum, frame: campaign.request_cancel())
            report = campaign.run()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        print(
            json.dumps(
                dict(
                    event="campaign_finished",
                    total=report["total"],
                    native_successes=report["native_successes"],
                    censored=len(report["censored_ids"]),
                    exit_status=report["exit_status"],
                )
            )
        )
        return report["exit_status"]
    except Exception as error:
        print(
            json.dumps(dict(event="campaign_error", error_type=type(error).__name__)),
            file=sys.stderr,
        )
        return 3


if __name__ == "__main__":
    sys.exit(main())
