"""Fixed cohorts finish after failures and preserve cancellation and cost accounting."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from event_trigger.evaluation.campaign import Campaign, load_plan, native_outcome
from event_trigger.evaluation.cohort import CohortProcesses


class EvaluationCampaignTests(unittest.TestCase):
    def test_native_failures_do_not_stop_remaining_cohort(self):
        processes = CohortProcesses(["a", "b", "c"])
        for key in ("a", "b", "c"):
            child = Mock()
            child.poll.return_value = 0
            self.assertIs(processes.start(key, lambda: child), child)
            processes.record_result(key, False)
            self.assertFalse(processes.snapshot()["stopped"])
        self.assertEqual(processes.snapshot()["unfinished"], 0)

    def test_cancel_signals_only_owned_processes_and_censors_partial_false(self):
        processes = CohortProcesses(["a", "b"])
        child, watcher, unrelated = Mock(), Mock(), Mock()
        child.poll.return_value = watcher.poll.return_value = None
        processes.start("a", lambda: child)
        processes.start_watcher("a", lambda: watcher)
        processes.cancel()
        child.terminate.assert_called_once()
        watcher.terminate.assert_called_once()
        unrelated.terminate.assert_not_called()
        processes.record_result("a", False)
        self.assertIsNone(processes.snapshot()["episodes"]["a"]["native_success"])
        self.assertIsNone(processes.start("b", lambda: unrelated))

    def test_host_incomplete_false_is_not_native_failure(self):
        self.assertEqual(
            native_outcome(
                dict(native_success=False, reason="host_exception_incomplete"), 1
            )[0],
            None,
        )
        self.assertEqual(
            native_outcome(dict(native_success=True, terminated=True), 1)[0], True
        )
        self.assertEqual(
            native_outcome(dict(native_success=False, truncated=True), 1)[0], False
        )

    def test_frozen_batch_completes_every_selected_seed_and_publishes_final_usage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "project"
            (source / "docs").mkdir(parents=True)
            content = b"fixed project code\n"
            (source / "module.py").write_bytes(content)
            (source / "docs/PACKAGE_CONTENTS.json").write_text(
                json.dumps(
                    dict(
                        files=[
                            dict(
                                path="module.py",
                                sha256=hashlib.sha256(content).hexdigest(),
                            )
                        ]
                    )
                )
            )
            config = root / "config.json"
            config.write_text("{}")
            cohort = [dict(seed=100000 + i, episode_index=i) for i in range(4)]
            plan_path = root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    dict(
                        source_root=str(source),
                        task="arbitrary_task",
                        cohort=cohort,
                        expected_count=4,
                        workers=[dict(config=str(config))],
                        watch_video=False,
                        resident_models=False,
                    )
                )
            )
            launched = []

            def launch(argv, **kwargs):
                output = Path(argv[argv.index("--output") + 1])
                output.mkdir(parents=True)
                (output / "result.json").write_text(
                    json.dumps(dict(native_success=False))
                )
                private = output / "private"
                private.mkdir()
                (private / "token_usage.json").write_text(
                    json.dumps(
                        dict(
                            usage=dict(
                                total=dict(
                                    totalTokens=100,
                                    inputTokens=90,
                                    cachedInputTokens=40,
                                    outputTokens=10,
                                    reasoningOutputTokens=8,
                                )
                            )
                        )
                    )
                )
                launched.append(argv)
                child = Mock()
                child.pid = 100 + len(launched)
                child.poll.return_value = child.wait.return_value = 0
                return child

            batch = root / "batch"
            result = Campaign(load_plan(plan_path), batch, popen=launch).run()
            self.assertEqual(len(launched), 4)
            self.assertEqual(result["native_failures"], 4)
            self.assertEqual(result["completed_native"], 4)
            self.assertEqual(result["exit_status"], 0)
            self.assertEqual(result["native_success_rate"], 0)
            tokens = json.loads((batch / "TOKEN_USAGE.json").read_text())
            self.assertEqual(tokens["completed_usage_totals"]["total_tokens"], 400)
            self.assertEqual(
                tokens["mean_tokens_per_completed_trajectory"]["total_tokens"], 100
            )
            self.assertEqual(
                (batch / "provenance/project/module.py").read_bytes(), content
            )
            self.assertFalse((batch / "STOP.json").exists())
