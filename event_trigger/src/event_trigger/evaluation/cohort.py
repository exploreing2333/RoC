"""Fixed-cohort process ownership; no success-rate stopping or actor dependencies."""

from copy import deepcopy
import subprocess
import threading
import time


class CohortProcesses:
    """Launch each cohort episode once and cancel only registered processes."""

    def __init__(self, episode_ids):
        ids = list(episode_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("A nonempty fixed cohort with unique IDs is required")
        self._lock = threading.Lock()
        self._rows = {
            key: dict(status="pending", native_success=None, censored=False)
            for key in ids
        }
        self._owned = {}
        self._signaled = set()
        self._stopped = False
        self._stop_reason = None

    def start(self, episode_id, create_cli):
        """Atomically launch/register one CLI; return None after the gate stops."""
        with self._lock:
            row = self._rows[episode_id]
            if self._stopped:
                return None
            if row["status"] != "pending":
                raise ValueError("Each cohort ID may be launched only once")
            try:
                cli = create_cli()
            except Exception:
                row.update(status="incomplete", censored=True)
                raise
            self._owned[episode_id] = [cli, None]
            row["status"] = "running"
            return cli

    def start_watcher(self, episode_id, create_watcher):
        """Register an optional owned watcher without racing cancellation."""
        with self._lock:
            row = self._rows[episode_id]
            if self._stopped or row["status"] != "running":
                return None
            handles = self._owned[episode_id]
            if handles[1] is not None:
                raise ValueError("A watcher is already registered")
            if handles[0].poll() is not None:
                return None
            handles[1] = create_watcher()
            return handles[1]

    def record_result(self, episode_id, native_success):
        """Record a completed native bool, or None for an incomplete attempt.

        Call immediately after reading the native result, before rendering or
        token accounting. Results following requested cancellation stay censored;
        interruption output must never become a native failure. Keep raw files.
        """
        if native_success is not None and type(native_success) is not bool:
            raise ValueError("native_success must be True, False or None")
        with self._lock:
            row = self._rows[episode_id]
            if row["status"] in ("cancel_requested", "canceled"):
                return self._snapshot_locked()
            if row["status"] != "running" and not (
                row["status"] == "pending" and native_success is None
            ):
                raise ValueError("A result requires a running, unresolved cohort ID")
            if native_success is not None and self._owned[episode_id][0].poll() is None:
                raise ValueError(
                    "A native result requires the owned CLI to have exited"
                )
            row.update(
                status="finished" if native_success is not None else "incomplete",
                native_success=native_success,
                censored=native_success is None,
            )
            return self._snapshot_locked()

    def _terminate_locked(self, episode_id, process):
        if process is None or process in self._signaled or process.poll() is not None:
            return
        try:
            # Popen.terminate() is SIGTERM on the Linux campaign host. No PID
            # scan, process group, descendants, other campaign or SIGKILL.
            process.terminate()
        except OSError as error:
            self._rows[episode_id].setdefault("cleanup_errors", []).append(str(error))
        else:
            self._signaled.add(process)

    def _stop_locked(self, reason):
        if self._stopped:
            return
        self._stopped = True
        self._stop_reason = reason
        for key, row in self._rows.items():
            if row["status"] == "pending":
                row.update(status="not_started", censored=True)
            elif row["status"] == "running" and self._owned[key][0].poll() is None:
                row.update(status="cancel_requested", censored=True)
                for process in self._owned[key]:
                    self._terminate_locked(key, process)
            # Already exited CLIs still have their genuine result recorded by
            # their worker; completed outcomes remain factual.

    def cancel(self, reason="user_cancel"):
        """Stop scheduling and SIGTERM only registered handles on parent abort."""
        with self._lock:
            self._stop_locked(reason)
            return self._snapshot_locked()

    def cleanup(self, episode_id, timeout=15):
        """SIGTERM/reap this ID's owned CLI and watcher, including on exceptions.

        TimeoutExpired propagates after trying both handles. Keep the worker
        idle/report the timeout; there is deliberately no SIGKILL escalation.
        """
        if timeout < 0:
            raise ValueError("timeout must be non-negative")
        with self._lock:
            row = self._rows[episode_id]
            handles = tuple(self._owned.get(episode_id, ()))
            if row["status"] == "running" and handles[0].poll() is None:
                row.update(status="cancel_requested", censored=True)
            for process in handles:
                self._terminate_locked(episode_id, process)
        deadline = time.monotonic() + timeout
        expired = []
        for process in handles:
            if process is not None:
                try:
                    process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired as error:
                    expired.append(error)
        with self._lock:
            row = self._rows[episode_id]
            if row["status"] == "cancel_requested" and all(
                process is None or process.poll() is not None for process in handles
            ):
                row["status"] = "canceled"
        if expired:
            raise expired[0]
        return self.snapshot()

    def _snapshot_locked(self):
        wins = sum(row["native_success"] is True for row in self._rows.values())
        unfinished = sum(
            row["status"] in ("pending", "running") for row in self._rows.values()
        )
        return dict(
            total=len(self._rows),
            wins=wins,
            unfinished=unfinished,
            stopped=self._stopped,
            stop_reason=self._stop_reason,
            episodes=deepcopy(self._rows),
        )

    def snapshot(self):
        """Detached, thread-safe parent state; never deliver this to an actor."""
        with self._lock:
            return self._snapshot_locked()
