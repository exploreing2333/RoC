"""Sensor-only environment binding keeps guarded execution and strict flags."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from event_trigger import bindings


class SensorRecordingTests(unittest.TestCase):
    def settings(self, options=None):
        return {
            "environment": {
                "factory": "fake:environment",
                "root": "/configured/environment",
                "options": options or {},
            }
        }

    def test_default_environment_requests_no_physics_capture(self):
        factory = Mock()
        with (
            patch.object(bindings, "configuration", return_value=self.settings()),
            patch.object(bindings, "factory", return_value=factory),
        ):
            result = bindings.create_environment(
                Path("/output"), 8, "generic_task", controller_mode="guarded"
            )
        self.assertIs(result, factory.return_value)
        self.assertEqual(
            factory.call_args.kwargs,
            {"controller_mode": "guarded", "record_physics_video": False},
        )

    def test_explicit_false_can_override_an_older_recording_request(self):
        factory = Mock()
        with (
            patch.object(
                bindings,
                "configuration",
                return_value=self.settings({"record_physics_video": False}),
            ),
            patch.object(bindings, "factory", return_value=factory),
        ):
            bindings.create_environment(
                Path("/output"),
                8,
                "generic_task",
                controller_mode="guarded",
                record_physics_video=True,
            )
        self.assertFalse(factory.call_args.kwargs["record_physics_video"])

    def test_recording_opt_out_does_not_allow_unguarded_control(self):
        factory = Mock()
        with (
            patch.object(bindings, "configuration", return_value=self.settings()),
            patch.object(bindings, "factory", return_value=factory),
            self.assertRaisesRegex(ValueError, "guarded"),
        ):
            bindings.create_environment(
                Path("/output"), 8, "generic_task", controller_mode="unvalidated"
            )
        factory.assert_not_called()

    def test_non_boolean_recording_flags_are_rejected_before_factory_execution(self):
        for flag in ("false", 0, None):
            factory = Mock()
            with (
                self.subTest(flag=flag),
                patch.object(
                    bindings,
                    "configuration",
                    return_value=self.settings({"record_physics_video": flag}),
                ),
                patch.object(bindings, "factory", return_value=factory),
                self.assertRaisesRegex(ValueError, "boolean"),
            ):
                bindings.create_environment(
                    Path("/output"), 8, "generic_task", controller_mode="guarded"
                )
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
