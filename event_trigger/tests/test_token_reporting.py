"""Episode accounting uses cumulative snapshots once, without censored-outcome bias."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from event_trigger.reporting import batch_tokens, publish_batch_tokens


class TokenReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.batch = Path(self.temp.name)
        self.cohort = [dict(seed=100000 + i, episode_index=i) for i in range(4)]
        self.write(self.batch / "SEEDS.json", self.cohort)

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def episode(self, index, total, status, success=None):
        row = self.cohort[index]
        path = self.batch / "runs" / f"episode_s{row['seed']}_e{row['episode_index']}"
        if total is not None:
            self.write(
                path / "private/token_usage.json",
                dict(
                    usage=dict(
                        total=dict(
                            totalTokens=total,
                            inputTokens=total - 10,
                            cachedInputTokens=20,
                            outputTokens=10,
                            reasoningOutputTokens=7,
                        )
                    )
                ),
            )
        if status != "pending":
            self.write(
                path / "result.json",
                dict(native_success=success if success is not None else False),
            )
        return str(row["seed"]), dict(status=status, native_success=success)

    def prepare(self):
        rows = [
            self.episode(0, 100, "finished", True),
            self.episode(1, 200, "finished", False),
            self.episode(2, 300, "canceled"),
            self.episode(3, None, "pending"),
        ]
        self.write(self.batch / "CAMPAIGN_STATE.json", dict(episodes=dict(rows)))

    def test_counts_success_and_failure_once_and_excludes_canceled_partial_result(self):
        self.prepare()
        report = batch_tokens(self.batch)
        self.assertEqual(report["completed_episodes"], 2)
        self.assertEqual(report["completed_usage_totals"]["total_tokens"], 300)
        self.assertEqual(
            report["mean_tokens_per_completed_trajectory"]["total_tokens"], 150
        )
        self.assertEqual(report["latest_reported_usage_totals"]["total_tokens"], 600)
        self.assertEqual(report["completed_usage_totals"]["input_tokens"], 280)
        self.assertEqual(report["completed_usage_totals"]["cached_input_tokens"], 40)
        self.assertIsNone(report["episodes"][2]["native_success"])

    def test_completed_missing_usage_is_not_treated_as_zero(self):
        self.prepare()
        registry = json.loads((self.batch / "CAMPAIGN_STATE.json").read_text())
        key, row = self.episode(3, None, "finished", False)
        registry["episodes"][key] = row
        self.write(self.batch / "CAMPAIGN_STATE.json", registry)
        report = batch_tokens(self.batch)
        self.assertEqual(report["completed_episodes"], 3)
        self.assertEqual(report["completed_episodes_with_usage"], 2)
        self.assertEqual(report["completed_episodes_missing_usage"], 1)
        self.assertEqual(
            report["mean_tokens_per_completed_trajectory"]["total_tokens"], 150
        )

    def test_repeated_refresh_uses_new_cumulative_value_without_summing_old_snapshot(
        self,
    ):
        self.prepare()
        publish_batch_tokens(self.batch)
        self.episode(0, 400, "finished", True)
        report = publish_batch_tokens(self.batch)
        self.assertEqual(report["completed_usage_totals"]["total_tokens"], 600)
        self.assertEqual(
            report["mean_tokens_per_completed_trajectory"]["total_tokens"], 300
        )
        self.assertEqual(
            len((self.batch / "TOKEN_USAGE.csv").read_text().splitlines()), 5
        )

    def test_network_rerun_seed_is_excluded_from_both_mean_terms_not_total_spend(self):
        self.prepare()
        self.write(
            self.batch / "TOKEN_ACCOUNTING.json", dict(network_rerun_seeds=[100001])
        )
        report = publish_batch_tokens(self.batch)
        self.assertEqual(report["completed_episodes"], 2)
        self.assertEqual(report["completed_episodes_with_usage"], 2)
        self.assertEqual(report["mean_episode_count"], 1)
        self.assertEqual(report["completed_usage_totals"]["total_tokens"], 100)
        self.assertEqual(
            report["mean_tokens_per_completed_trajectory"]["total_tokens"], 100
        )
        self.assertEqual(report["latest_reported_usage_totals"]["total_tokens"], 600)
        self.assertFalse(report["episodes"][1]["included_in_mean"])
        self.assertEqual(
            report["episodes"][1]["mean_exclusion_reason"], "network_rerun"
        )

    def test_inconsistent_usage_is_rejected(self):
        self.prepare()
        row = self.cohort[0]
        path = (
            self.batch
            / "runs"
            / f"episode_s{row['seed']}_e{row['episode_index']}"
            / "private/token_usage.json"
        )
        value = json.loads(path.read_text())
        value["usage"]["total"]["totalTokens"] += 1
        self.write(path, value)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            batch_tokens(self.batch)
