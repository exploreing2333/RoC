"""Parent-side process handles for episodes sharing one sequential model host."""

import json
import os
from pathlib import Path
import subprocess
import time

from .campaign import atomic_json


def process_identity(pid):
    """A PID alone must never attach to a different, recycled process."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
        if fields[0] == "Z":
            return None
        return dict(
            pid=pid,
            start_ticks=fields[19],
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        )
    except (FileNotFoundError, ProcessLookupError):
        return None


class AttachedProcess:
    """Reconnect a campaign CLI to its own durable, detached resident host."""

    def __init__(self, identity):
        self.identity = identity
        self.pid = identity["pid"]

    def poll(self):
        return None if process_identity(self.pid) == self.identity else 1

    def terminate(self):
        if self.poll() is None:
            os.kill(self.pid, 15)

    def wait(self, timeout=None):
        started = time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic() - started >= timeout:
                raise subprocess.TimeoutExpired("resident host cleanup", timeout)
            time.sleep(0.05)
        return self.poll()


class EpisodeHandle:
    """Popen-compatible completion boundary for a single resident-worker job."""

    def __init__(self, process, job):
        self.process, self.job = process, Path(job)
        self.pid = process.pid
        self.terminated = False

    def poll(self):
        path = self.job / "result.json"
        if path.exists():
            return json.loads(path.read_text())["returncode"]
        code = self.process.poll()
        return None if code is None else (code or 1)

    def terminate(self):
        if self.poll() is None:
            self.terminated = True
            self.process.terminate()

    def wait(self, timeout=None):
        started = time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic() - started >= timeout:
                raise subprocess.TimeoutExpired("resident episode", timeout)
            time.sleep(0.05)
        code = self.poll()
        # SIGTERM does not create a reusable host. Await actual process cleanup
        # when it has exited; a completed logical job otherwise retains weights.
        if code or self.terminated:
            remaining = (
                None
                if timeout is None
                else max(0, timeout - (time.monotonic() - started))
            )
            self.process.wait(timeout=remaining)
        elif self.process.poll() is not None:
            self.process.wait()
        return code


class ResidentProcess:
    def __init__(
        self,
        directory,
        *,
        popen=subprocess.Popen,
        persistent=False,
        executor=None,
        identity=None,
    ):
        self.directory, self.popen = Path(directory), popen
        self.process = None
        self.log = None
        self.generation = -1
        self.number = 0
        self.active = None
        self.persistent, self.executor, self.identity = persistent, executor, identity

    def _restore(self):
        if not self.persistent or self.process is not None:
            return
        generations = sorted(self.directory.glob("generation_*"))
        if not generations:
            return
        self.root = generations[-1]
        self.generation = int(self.root.name.rsplit("_", 1)[1])
        receipt = self.root / "host.json"
        if not receipt.exists():
            raise RuntimeError(
                "Resident launch has no process receipt; do not duplicate an uncertain launch"
            )
        metadata = json.loads(receipt.read_text())
        self.process = AttachedProcess(metadata["process_identity"])
        jobs = sorted(self.root.glob("job_*"))
        self.number = len(jobs)
        self.active = EpisodeHandle(self.process, jobs[-1]) if jobs else None
        self.log = None
        changed = (
            metadata.get("identity") != self.identity
            or metadata.get("executor") != self.executor
        )
        failed = self.active is not None and self.active.poll() not in (None, 0)
        if changed or failed or (self.root / "STOP.json").exists():
            if self.active is not None and self.active.poll() is None:
                raise RuntimeError(
                    "Cannot replace a resident generation with an unresolved job"
                )
            if self.process.poll() is None:
                atomic_json(self.root / "STOP.json", {})
                self.process.wait(timeout=30)

    def launch(self, argv, *, cwd, env, log_path):
        self._restore()
        if self.active is not None and self.active.poll() is None:
            raise RuntimeError("A worker cannot run overlapping episodes")
        if self.process is not None and self.process.poll() is not None:
            self.process.wait()
            if self.log is not None:
                self.log.close()
            self.process = None
        if self.process is None:
            self.generation += 1
            self.number = 0
            self.root = self.directory / ("generation_%03d" % self.generation)
            self.root.mkdir(parents=True, mode=0o700)
            self.log = (self.root / "worker.log").open("a")
            command = [
                argv[0],
                "-u",
                "-B",
                "-m",
                "event_trigger.evaluation.resident_worker",
                "--directory",
                str(self.root),
            ]
            if self.executor:
                command += ["--executor", self.executor]
            # A directory without host.json is an uncertain launch, never an
            # invitation to create a duplicate process on the next CLI call.
            self.process = self.popen(
                command,
                cwd=cwd,
                env=env,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            if self.persistent:
                identity = process_identity(self.process.pid)
                if identity is None:
                    raise RuntimeError(
                        "Resident process exited before its launch identity was recorded"
                    )
                atomic_json(
                    self.root / "host.json",
                    dict(
                        process_identity=identity,
                        identity=self.identity,
                        executor=self.executor,
                    ),
                )
        job = self.root / ("job_%06d" % self.number)
        job.mkdir(mode=0o700)
        self.number += 1
        # Keep the ordinary CLI argument contract; only the host lifetime changes.
        arguments = argv[argv.index("event_trigger.cli") + 1 :]
        atomic_json(job / "request.json", dict(argv=arguments, log=str(log_path)))
        self.active = EpisodeHandle(self.process, job)
        return self.active

    def close_idle(self, timeout=30):
        """Reconnect and request graceful exit only after a confirmed job end."""
        generations = sorted(self.directory.glob("generation_*"))
        if not generations:
            return dict(status="already_exited", directory=str(self.directory))
        root = generations[-1]
        result = dict(generation=str(root))
        receipt = root / "host.json"
        if not receipt.exists():
            return dict(result, status="busy", reason="unconfirmed_process_identity")
        metadata = json.loads(receipt.read_text())
        identity = metadata["process_identity"]
        result["pid"] = identity["pid"]
        if process_identity(identity["pid"]) != identity:
            return dict(result, status="already_exited")
        jobs = sorted(root.glob("job_*"))
        if jobs:
            completion = jobs[-1] / "result.json"
            if not completion.exists():
                return dict(result, status="busy", reason="job_completion_unconfirmed")
            completed = json.loads(completion.read_text())
            if (
                type(completed.get("returncode")) is not int
                or completed.get("worker_pid", identity["pid"]) != identity["pid"]
            ):
                return dict(result, status="busy", reason="job_completion_invalid")
        # Recheck identity before touching this generation's stop file. Never
        # signal a recycled PID, force-kill a timeout, or create another host.
        if process_identity(identity["pid"]) != identity:
            return dict(result, status="already_exited")
        atomic_json(root / "STOP.json", {})
        process = AttachedProcess(identity)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return dict(result, status="timeout", graceful_stop_requested=True)
        return dict(result, status="closed", graceful_stop_requested=True)

    def close(self, timeout=30):
        if self.process is None:
            return
        try:
            if self.process.poll() is None:
                if self.active is not None and self.active.poll() != 0:
                    self.process.terminate()
                else:
                    atomic_json(self.root / "STOP.json", {})
            self.process.wait(timeout=timeout)
        finally:
            if self.log is not None:
                self.log.close()
