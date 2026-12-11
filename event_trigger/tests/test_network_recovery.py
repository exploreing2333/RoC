"""Network errors are recoverable; task, auth and contract errors are not."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from event_trigger.policy_agent.robodojo.skill.network_recovery import (
    is_network_error,
    is_provider_refusal,
    provider_rejection_diagnosis,
    retry_delay,
    terminal_turn,
)


class NetworkRecoveryTests(unittest.TestCase):
    def test_gateway_flag_is_not_evidence_of_the_specific_conversation_stop_code(self):
        error = dict(
            error=dict(
                type="new_api_error",
                code="invalid_prompt",
                message="OpenAI responses stream error: invalid_prompt - prompt was flagged as potentially "
                "violating our usage policy (request id: provider-123)",
            )
        )
        diagnosis = provider_rejection_diagnosis(error)
        self.assertEqual(diagnosis["category"], "provider_reported_content_rejection")
        self.assertEqual(diagnosis["structured_error_codes"], ["invalid_prompt"])
        self.assertEqual(diagnosis["classification_basis"], "provider_message")
        self.assertFalse(diagnosis["conversation_stop_code_observed"])
        self.assertEqual(
            diagnosis["account_block_status"], "not_established_by_this_error"
        )
        self.assertEqual(diagnosis["provider_request_ids"], ["provider-123"])
        self.assertFalse(diagnosis["automatic_model_retry"])
        self.assertEqual(diagnosis["extra_model_calls"], 0)

    def test_structured_stop_code_and_plain_validation_are_distinct(self):
        import json

        error = dict(
            error=dict(
                code="misalignment_policy_violation", message="Conversation stopped"
            )
        )
        diagnosis = provider_rejection_diagnosis(json.dumps(error))
        self.assertTrue(diagnosis["conversation_stop_code_observed"])
        self.assertEqual(diagnosis["classification_basis"], "structured_error_code")
        diagnosis = provider_rejection_diagnosis(
            dict(code="invalid_prompt", message="Invalid image count")
        )
        self.assertEqual(diagnosis["category"], "other_provider_error")
        self.assertFalse(diagnosis["conversation_stop_code_observed"])

    def test_recorded_routing_and_reconnection_errors_are_retryable(self):
        for error in (
            dict(message="workspace routing discovery failed", codexErrorInfo="other"),
            dict(
                message="Reconnecting... waiting for network",
                codexErrorInfo=dict(
                    responseStreamDisconnected=dict(httpStatusCode=None)
                ),
                additionalDetails="Connection failed: error sending request",
            ),
            dict(message="HTTP 503 service unavailable"),
        ):
            with self.subTest(error=error):
                self.assertTrue(is_network_error(error))

    def test_permanent_errors_are_not_disguised_as_network_outages(self):
        for message in (
            "Invalid decision schema",
            "Authentication failed",
            "Quota exhausted",
            "Permission denied",
            "Target exceeds 5 cm",
            "invalid_prompt: usage policy; prior ReadTimeout and HTTP 504",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_network_error(dict(message=message)))

    def test_timeout_names_and_nested_http_status_are_retryable(self):
        for error in (
            dict(message="ReadTimeout"),
            dict(message="ConnectTimeout"),
            dict(message="TimeoutError: request timed out"),
            dict(message="HTTP status code: 504"),
            dict(message="Deadline exceeded"),
            dict(
                codexErrorInfo=dict(responseStreamDisconnected=dict(httpStatusCode=504))
            ),
            dict(error=dict(status_code=408)),
            dict(error=dict(http_status="503")),
        ):
            with self.subTest(error=error):
                self.assertTrue(is_network_error(error))

    def test_temporary_api_rejections_are_retryable_without_misclassifying_policy_blocks(
        self,
    ):
        for error in (
            dict(message="HTTP 429 too many requests"),
            dict(message="server_is_overloaded"),
            dict(message="HTTP 503 safety service temporarily unavailable"),
            dict(error=dict(status_code=409)),
        ):
            with self.subTest(error=error):
                self.assertTrue(is_network_error(error))
                self.assertFalse(is_provider_refusal(error))
        for error in (
            dict(
                message="invalid_prompt: prompt was flagged as violating our usage policy"
            ),
            dict(code="misalignment_policy_violation"),
            dict(code="content_policy_violation"),
        ):
            with self.subTest(error=error):
                self.assertTrue(is_provider_refusal(error))
                self.assertFalse(is_network_error(error))
        for error in (
            dict(message="HTTP429 quota exhausted"),
            dict(code="project_spend_limit_exceeded", status_code=429),
        ):
            with self.subTest(error=error):
                self.assertFalse(is_network_error(error))

    def test_uncertain_start_waits_without_restarting_inference(self):
        from event_trigger.policy_agent.robodojo.skill.decision_loop import _start_decision

        calls = []
        reads = 0

        def request(method, params, timeout):
            nonlocal reads
            calls.append(method)
            if method == "turn/start":
                raise TimeoutError("Start receipt lost")
            reads += 1
            if reads <= 22:
                if reads % 2:
                    raise TimeoutError("Read receipt lost")
                return dict(
                    thread=dict(id="thread", turns=[dict(id="old", status="completed")])
                )
            return dict(
                thread=dict(
                    id="thread",
                    turns=[
                        dict(id="old", status="completed"),
                        dict(id="current", status="inProgress"),
                    ],
                )
            )

        with TemporaryDirectory() as temp:
            policy = SimpleNamespace(
                thread_id="thread",
                workspace=Path(temp),
                timeout=5,
                _known_turn_ids={"old"},
                transport=SimpleNamespace(request=request),
            )
            with patch(
                "event_trigger.policy_agent.robodojo.skill.decision_loop.time.sleep"
            ) as sleep:
                result = _start_decision(
                    policy, dict(threadId="thread"), SimpleNamespace(tick=17)
                )
            self.assertEqual(result["turn"]["id"], "current")
            self.assertEqual(calls.count("turn/start"), 1)
            self.assertEqual(calls.count("thread/read"), 23)
            self.assertEqual(sleep.call_args.args, (60,))
            self.assertEqual(policy._known_turn_ids, {"old", "current"})

    def test_successful_start_does_not_add_a_status_probe(self):
        from event_trigger.policy_agent.robodojo.skill.decision_loop import _start_decision

        with TemporaryDirectory() as temp:
            calls = []

            def request(method, params, timeout):
                calls.append(method)
                return dict(turn=dict(id="current"))

            policy = SimpleNamespace(
                thread_id="thread",
                workspace=Path(temp),
                timeout=5,
                transport=SimpleNamespace(request=request),
            )
            result = _start_decision(policy, {}, SimpleNamespace(tick=0))
            self.assertEqual(result["turn"]["id"], "current")
            self.assertEqual(calls, ["turn/start"])

    def test_provider_hold_accepts_only_resolution_for_the_exact_blocked_request(self):
        import json
        from event_trigger.policy_agent.robodojo.skill.decision_loop import _hold_provider_refusal

        with TemporaryDirectory() as temp:
            root = Path(temp)
            policy = SimpleNamespace(workspace=root, thread_id="thread")
            rollout = SimpleNamespace(
                tick=17,
                request=dict(
                    request_id="request", observation_path="/episode/observation.json"
                ),
            )
            resolution = dict(
                thread_id="thread",
                turn_id="old",
                request_id="request",
                step_id=17,
                resolution="provider_confirmed_cleared",
                provider_reference="support-reference",
                reason="Provider confirmed resolution",
            )
            path = root / "provider_resolution.json"
            path.write_text(json.dumps(resolution))

            def cleared_after_wait(seconds):
                self.assertEqual(seconds, 30)
                record = json.loads((root / "provider_blocked.json").read_text())
                self.assertEqual(record["status"], "provider_blocked")
                resolution["turn_id"] = "current"
                path.write_text(json.dumps(resolution))

            with patch(
                "event_trigger.policy_agent.robodojo.skill.decision_loop.time.sleep",
                side_effect=cleared_after_wait,
            ) as sleep:
                _hold_provider_refusal(
                    policy, "current", rollout, dict(code="content_policy_violation")
                )
            self.assertEqual(sleep.call_count, 1)
            record = json.loads((root / "provider_blocked.json").read_text())
            self.assertEqual(record["status"], "provider_resolution_recorded")
            self.assertEqual(
                record["resolution_requirement_source"], "local_framework_policy"
            )
            self.assertEqual(record["diagnosis"]["extra_model_calls"], 0)
            self.assertEqual(record["physical_actions"], 0)
            self.assertEqual(rollout.tick, 17)
            self.assertFalse((root / "result.json").exists())

    def test_backoff_caps_wait_time_without_a_retry_count_limit(self):
        self.assertEqual(
            [retry_delay(i) for i in (0, 1, 2, 3, 20, 1000)], [10, 20, 30, 60, 60, 60]
        )

    def test_only_the_exact_terminal_turn_can_clear_active_generation(self):
        for status in ("inProgress", "completed", "failed", "interrupted"):
            turn = dict(id="current", status=status)
            state = dict(thread=dict(id="thread", turns=[turn]))
            with self.subTest(status=status):
                self.assertEqual(
                    terminal_turn(state, "thread", "current"),
                    None if status == "inProgress" else turn,
                )
                self.assertIsNone(terminal_turn(state, "other", "current"))
                self.assertIsNone(terminal_turn(state, "thread", "old"))
