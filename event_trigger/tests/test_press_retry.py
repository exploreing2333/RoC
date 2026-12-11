"""A kinematic reversal cannot prove a completed contact attempt."""

from tempfile import TemporaryDirectory
import unittest

from support import session_double, mixed_response


class PressRetryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = session_double(self.tmp.name)
        self.s._prepare_fresh_system0_proposal()
        self.s.publish("candidate")
        self.s.run_approved_policy(mixed_response(self.s, "approve", 1))
        self.scope = dict(press_motion={"left": dict(descended=True, retreated=True)})
        self.s._mixed_grasp_scope = lambda: self.scope

    def correction(self, status="uncertain", dz=-0.01):
        response = mixed_response(self.s, "eef", 2)
        response["assessment"].update(
            execution_status=status, intent_status="misaligned"
        )
        response["target"]["left"]["position"][2] += dz
        return response

    def test_misaligned_intent_still_permits_a_local_correction_after_reversal(self):
        s = self.s
        before = (s.task.take_action_cnt, s.model.step_count, s.owner_epoch)
        for status in ("uncertain", "progressing", "recovered"):
            with self.subTest(status=status):
                s._validate_mixed(self.correction(status))
        self.assertEqual(
            before, (s.task.take_action_cnt, s.model.step_count, s.owner_epoch)
        )

    def test_measured_reversal_does_not_block_aligned_policy_continuation(self):
        response = mixed_response(self.s, "approve", 2)
        response["assessment"]["execution_status"] = "uncertain"
        before = self.s.task.take_action_cnt
        self.s._validate_mixed(response)
        self.assertEqual(self.s.task.take_action_cnt, before)

    def test_uncertainty_alone_does_not_authorize_correction(self):
        response = self.correction()
        response["assessment"]["intent_status"] = "aligned"
        with self.assertRaises(ValueError):
            self.s._validate_mixed(response)
