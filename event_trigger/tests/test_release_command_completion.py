"""Opening onset cannot cancel the remaining native release command phase."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from support import composition, evidence, mixed_response
import test_release_windows as fixture
from test_combined_semantic_review import ready
from test_successor_recurrence import transaction
from event_trigger.engine.hybrid_session import HybridDirectSession
from event_trigger.engine.release_review import open_command_complete
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class ReleaseCommandCompletionTests(unittest.TestCase):
    setUp = fixture.ReleaseWindowTests.setUp
    enter = fixture.ReleaseWindowTests.enter

    def native_open_semantics(self, arm="left", threshold=0.8):
        index = 6 if arm == "left" else 13
        self.s.native.robot = SimpleNamespace(
            **{
                f"is_{arm}_gripper_open": lambda: (
                    self.s.task.ownrobot.state[index] > threshold
                )
            }
        )

    def observed_opening(self, opening):
        s = self.s
        action = s.task.ownrobot.get_qpos()
        action[6] = opening
        s.task.ownrobot.state[:] = action
        s.task.take_action_cnt += 1
        s.native.last_obs = s.native.observation()
        with patch.object(HybridDirectSession, "_append_native_row"):
            s._append_native_row(dict(action=action))
        for a in s.model.pending_actions:
            a[6] = 0.95
        s._next_event = s._operation_event()
        return s.publish("Actual opening; next commands continue the same release")

    def test_partial_opening_keeps_motion_but_excludes_completion_and_handback(self):
        self.enter()
        self.native_open_semantics()
        packet = self.observed_opening(0.6553372)
        self.assertEqual(
            packet["mixed_control"]["release_handback_options"], {"left": []}
        )
        self.assertIn("approve", packet["allowed_decisions"])
        for mode in (
            "keep_system0",
            "complete_subtask",
            "accept_transition",
            "verify_completion",
        ):
            self.assertNotIn(mode, packet["allowed_decisions"])
        DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        response = mixed_response(self.s, "keep_system0")
        response.update(
            evidence=evidence(self.s), release_outcomes={"left": "released"}
        )
        with self.assertRaisesRegex(ValueError, "command phase"):
            self.s._validate_interaction_handback(response, validate_action=False)
        self.assertEqual(self.s.task.actuator_calls, [])
        self.assertIsNotNone(self.s._mixed_grasp)

    def test_actual_command_completion_enables_existing_joint_review(self):
        self.enter()
        self.native_open_semantics()
        for opening in (0.6553372, 0.7063, 0.7627):
            packet = self.observed_opening(opening)
            self.assertNotIn("complete_subtask", packet["allowed_decisions"])
        packet = self.observed_opening(0.801863)
        self.assertEqual(
            packet["mixed_control"]["release_handback_options"], {"left": ["released"]}
        )
        self.assertIn("keep_system0", packet["allowed_decisions"])
        # Mechanical eligibility never commits an object outcome or stage.
        self.assertIsNotNone(self.s._mixed_grasp)
        self.assertFalse(self.s.finished)

    def test_adapter_predicate_is_used_instead_of_a_task_specific_threshold(self):
        self.native_open_semantics(threshold=0.7)
        self.s.task.ownrobot.state[6] = 0.75
        self.assertTrue(open_command_complete(self.s, "left", 0.75))
        self.s.task.ownrobot.state[6] = 0.65
        self.assertFalse(open_command_complete(self.s, "left", 0.65))
        # One hand cannot satisfy the other hand's command prerequisite.
        self.s.native.robot.is_right_gripper_open = lambda: False
        self.assertFalse(open_command_complete(self.s, "right", 1.0))

    def test_unavailable_adapter_capability_preserves_binary_command_contract(self):
        self.assertFalse(open_command_complete(self.s, "left", 0.49))
        self.assertTrue(open_command_complete(self.s, "left", 0.5))

    def test_candidate_opening_does_not_satisfy_actual_ack_prerequisite(self):
        self.enter()
        self.native_open_semantics(threshold=0.05)
        packet = self.s.publish("Future full opening is still unexecuted")
        self.assertEqual(
            packet["mixed_control"]["release_handback_options"], {"left": []}
        )

    def test_retained_handback_remains_available_when_release_is_cancelled(self):
        self.enter()
        self.native_open_semantics()
        self.s.task.take_action_cnt += 1
        for a in self.s.model.pending_actions:
            a[6] = 0.08
        packet = self.s.publish("Still held, fresh candidate cancels opening")
        self.assertEqual(
            packet["mixed_control"]["release_handback_options"], {"left": ["retained"]}
        )
        self.assertIn("keep_system0", packet["allowed_decisions"])

    def test_successor_and_terminal_share_the_same_mechanical_gate(self):
        for terminal in (False, True):
            with self.subTest(terminal=terminal), transaction() as (session, tools):
                ready(session, tools, terminal=terminal)
                session.native.robot = SimpleNamespace(
                    is_left_gripper_open=lambda: False
                )
                tools._packet(
                    dict(
                        result=None,
                        packet=session.publish(
                            "Visible successor, unfinished opening command"
                        ),
                    )
                )
                packet = tools.request
                self.assertNotIn("accept_transition", packet["allowed_decisions"])
                self.assertNotIn("verify_completion", packet["allowed_decisions"])
                self.assertNotIn("complete_subtask", packet["allowed_decisions"])
                self.assertIn("approve", packet["allowed_decisions"])
                DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
                session.native.robot.is_left_gripper_open = lambda: True
                tools._packet(
                    dict(result=None, packet=session.publish("Opening phase complete"))
                )
                self.assertIn(
                    "verify_completion" if terminal else "accept_transition",
                    tools.request["allowed_decisions"],
                )


if __name__ == "__main__":
    unittest.main()
