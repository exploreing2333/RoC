"""Support exports contain only matching public error metadata, never prompts."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class ProviderDiagnosticTests(unittest.TestCase):
    def test_export_matches_the_held_request_and_redacts_echoed_credentials(self):
        script = (
            Path(__file__).resolve().parents[1] / "tools/diagnose_provider_block.py"
        )
        spec = importlib.util.spec_from_file_location(
            "provider_diagnostic_tool", script
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            private = root / "runs/episode/private/codex"
            private.mkdir(parents=True)
            (root / "api").mkdir()
            (private / "provider_blocked.json").write_text(
                json.dumps(
                    dict(
                        request_id="current",
                        step_id=133,
                        scene_retained=True,
                        status="provider_blocked",
                    )
                )
            )
            rows = [
                dict(request_id="old", http_status=200, request=1),
                dict(
                    request_id="unrelated",
                    http_status=400,
                    request=2,
                    upstream_error_message="unrelated",
                ),
                dict(
                    request_id="current",
                    step_id=133,
                    http_status=400,
                    request=3,
                    upstream_error_code="invalid_prompt",
                    upstream_error_type="new_api_error",
                    upstream_error_message="prompt was flagged as violating usage policy sk-FAKE_TEST_KEY "
                    "Bearer FAKE_TOKEN (request id: support-reference)",
                    private_reasoning="MUST_NOT_EXPORT",
                    raw_request="MUST_NOT_EXPORT",
                ),
            ]
            (root / "api/requests.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            value = module.diagnose(root)
            encoded = json.dumps(value)
            self.assertEqual(value["request"]["request"], 3)
            self.assertEqual(value["latest_successful_request"]["request"], 1)
            self.assertEqual(
                value["diagnosis"]["provider_request_ids"], ["support-reference"]
            )
            self.assertNotIn("MUST_NOT_EXPORT", encoded)
            self.assertNotIn("sk-FAKE_TEST_KEY", encoded)
            self.assertNotIn("FAKE_TOKEN", encoded)
            self.assertEqual(value["export_model_calls"], 0)
            self.assertEqual(value["export_physical_actions"], 0)
            self.assertTrue(value["models_check_does_not_clear_blocked_request"])
