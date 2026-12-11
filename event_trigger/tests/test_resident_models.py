"""Reuse weights across nonconsecutive seeds without reusing episode evidence."""

from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from event_trigger.bindings import System0Interface
from event_trigger.model_lifecycle import ResidentModels
from event_trigger.evaluation.resident_process import ResidentProcess
from event_trigger.evaluation.resident_process import EpisodeHandle


class Backend:
    def __init__(self):
        self.episode_index = -1
        self.conditioner = SimpleNamespace(close=Mock(), reset=Mock())
        self._task_env = None
        self.pending_actions = deque()
        self.history = []
        self.pending_work = []
        self.drained = []

    def finish_episode(self):
        self.drained.extend(self.pending_work)
        self.pending_work.clear()

    def reset(self):
        self.finish_episode()
        self.episode_index += 1
        self.pending_actions.clear()
        self.history.clear()
        self.conditioner.reset()


class ResidentModelTests(unittest.TestCase):
    def test_reuses_weights_resets_history_and_exact_nonconsecutive_index(self):
        raw = Backend()
        model = System0Interface(raw)
        create = Mock(return_value=model)
        pool = ResidentModels()
        try:
            for index in (5, 17):
                self.assertIs(pool.acquire({"checkpoint": "a"}, create), model)
                pool.reset(model, index)
                self.assertEqual(raw.episode_index, index)
                self.assertEqual(raw.history, [])
                self.assertFalse(raw.pending_actions)
                raw.history.append("private episode image")
                raw.pending_actions.append("old action")
                raw.pending_work.append(index)
                raw._task_env = object()
                pool.release(model)
                self.assertIsNone(raw._task_env)
                self.assertFalse(raw.pending_work)
            create.assert_called_once()
            self.assertEqual(raw.drained, [5, 17])
            self.assertTrue(pool.receipt["weights_reused"])
            raw.conditioner.close.assert_not_called()
        finally:
            pool.close()
        raw.conditioner.close.assert_called_once()

    def test_rejects_overlapping_lease_and_changed_configuration(self):
        pool = ResidentModels()
        model = pool.acquire({"checkpoint": "a"}, lambda: System0Interface(Backend()))
        with self.assertRaises(RuntimeError):
            pool.acquire({"checkpoint": "a"}, Mock())
        pool.release(model)
        with self.assertRaises(RuntimeError):
            pool.acquire({"checkpoint": "b"}, Mock())
        pool.close()

    def test_rejects_provider_that_cannot_restore_episode_index(self):
        raw = Backend()
        raw.reset = lambda: None
        with self.assertRaises(RuntimeError):
            System0Interface(raw).reset_episode(17)

    def test_episode_composition_installed_once(self):
        script = """
from event_trigger.engine import episode_tools as adapter
from event_trigger.runtime import run_episode
calls = []
adapter.main = lambda: calls.append(adapter.EpisodeTools)
run_episode()
run_episode()
assert len(calls) == 2 and calls[0] is calls[1]
assert calls[0].__name__ == 'GraspMixTools'
"""
        subprocess.run(
            [sys.executable, "-B", "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_failed_host_wait_is_bounded_by_cleanup_deadline(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "result.json").write_text('{"returncode": 1}')
            process = Mock(pid=7)
            process.poll.return_value = None
            process.wait.side_effect = subprocess.TimeoutExpired("failed worker", 0.05)
            with self.assertRaises(subprocess.TimeoutExpired):
                EpisodeHandle(process, path).wait(timeout=0.05)
            self.assertLessEqual(process.wait.call_args.kwargs["timeout"], 0.05)

    def test_isolation_helper_enters_jail_before_exec(self):
        from unittest.mock import patch
        from event_trigger.policy_agent.robot_control import isolation_exec

        calls = []
        with (
            patch.object(
                sys,
                "argv",
                [
                    "isolate",
                    "--root",
                    "/jail",
                    "--cwd",
                    "/episode/agent",
                    "--",
                    "/bin/actor",
                    "--stdio",
                ],
            ),
            patch.object(
                isolation_exec,
                "child_setup",
                side_effect=lambda *a: calls.append(("jail", a)),
            ),
            patch.object(
                isolation_exec.os,
                "execvpe",
                side_effect=lambda *a: calls.append(("exec", a)),
            ),
        ):
            isolation_exec.main()
        self.assertEqual([x[0] for x in calls], ["jail", "exec"])
        self.assertEqual(calls[1][1][1], ["/bin/actor", "--stdio"])

    def test_real_worker_process_two_jobs_and_retirement_after_error(self):
        # Real IPC/processes, synthetic model and no simulation/GPT/GPU access.
        script = """
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
from event_trigger import bindings
from event_trigger.evaluation.resident_worker import serve
class Model:
    def __init__(self):
        self.conditioner=SimpleNamespace(close=lambda:None)
        self.history=[]
    def reset_episode(self,index):
        self.history.clear(); self.index=index
    def finish_episode(self): pass
def execute(args):
    out=Path(args[args.index('--output')+1]); out.mkdir()
    index=int(args[args.index('--episode-index')+1])
    if index==99: raise RuntimeError('synthetic episode error')
    pool=bindings._resident_models
    model=pool.acquire('fixed',Model); pool.reset(model,index)
    assert model.history==[]
    model.history.append(index)
    (out/'result.json').write_text(json.dumps(dict(native_success=True,pid=os.getpid(),index=index)))
    pool.release(model)
sys.exit(serve(sys.argv[1],execute=execute))
"""
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def popen(argv, **kwargs):
                return subprocess.Popen(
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

            worker = ResidentProcess(root / "worker", popen=popen)
            handles = []
            try:
                for index in (3, 10, 99, 18):
                    argv = [
                        sys.executable,
                        "-m",
                        "event_trigger.cli",
                        "run",
                        "--output",
                        str(root / str(index)),
                        "--episode-index",
                        str(index),
                    ]
                    handle = worker.launch(
                        argv,
                        cwd=os.getcwd(),
                        env=dict(os.environ),
                        log_path=root / ("%d.log" % index),
                    )
                    handles.append(handle)
                    self.assertEqual(handle.wait(timeout=30), 1 if index == 99 else 0)
                self.assertEqual(handles[0].pid, handles[1].pid)
                receipt = json.loads((handles[1].job / "result.json").read_text())
                self.assertEqual(receipt["model_lifecycle"]["model_load_count"], 1)
                self.assertTrue(receipt["model_lifecycle"]["weights_reused"])
                self.assertNotEqual(handles[2].pid, handles[3].pid)
            finally:
                worker.close()


if __name__ == "__main__":
    unittest.main()
