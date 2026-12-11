"""Episode spending boundaries preserve raw usage and close inference first."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from event_trigger.engine.episode_tools import finish_token_budget
from event_trigger.policy_agent.robodojo.skill.decision_loop import (
    TokenBudgetExceeded,
    _usage,
    _check_budget,
)


class TokenBudgetTests(unittest.TestCase):
    def test_cached_input_is_not_added_again_and_usage_is_not_clamped(self):
        with (
            TemporaryDirectory() as temp,
            patch.dict("os.environ", CODEX_MAX_TOTAL_TOKENS="20000000"),
        ):
            root = Path(temp)
            workspace = root / "codex"
            workspace.mkdir()
            policy = SimpleNamespace(workspace=workspace, thread_id="thread")
            rollout = SimpleNamespace(tick=4)

            def update(total):
                _usage(
                    policy,
                    dict(
                        turnId="one",
                        tokenUsage=dict(
                            total=dict(
                                totalTokens=total,
                                inputTokens=total - 100,
                                outputTokens=100,
                                cachedInputTokens=total - 200,
                                reasoningOutputTokens=80,
                            )
                        ),
                    ),
                    rollout,
                )

            update(19_999_999)
            with self.assertRaises(TokenBudgetExceeded):
                update(20_000_123)
            saved = json.loads((root / "token_usage.json").read_text())
            self.assertEqual(saved["usage"]["total"]["totalTokens"], 20_000_123)
            self.assertEqual(saved["configured_limit"], 20_000_000)
            with self.assertRaises(TokenBudgetExceeded):
                _check_budget(policy)

    def test_budget_stop_closes_inference_and_preserves_native_outcome(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            events = []
            worker = SimpleNamespace(close=lambda: events.append("inference_closed"))

            def finish(reason, *, early_stop):
                self.assertEqual(events, ["inference_closed"])
                events.append("scene_finished")
                self.assertTrue(early_stop)
                return dict(reason=reason, native_success=False, native_actions=13)

            rollout = SimpleNamespace(
                tick=13,
                result=None,
                session=SimpleNamespace(started=True, finished=False, _finish=finish),
            )
            finish_token_budget(
                worker, rollout, root, TokenBudgetExceeded(20_000_123, 20_000_000)
            )
            result = json.loads((root / "result.json").read_text())
            self.assertFalse(result["native_success"])
            self.assertEqual(result["reason"], "gpt_token_budget_exhausted")
            self.assertEqual(result["token_budget"]["total_tokens"], 20_000_123)
            self.assertFalse((root / "failure.json").exists())
            self.assertEqual(events, ["inference_closed", "scene_finished"])
