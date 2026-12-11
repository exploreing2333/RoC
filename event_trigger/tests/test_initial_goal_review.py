"""Initial semantic approval is compact and cannot bypass an action cue."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from support import composition, evidence, session_double
from event_trigger.engine.grasp_mix import GraspMixSession
from event_trigger.engine.hybrid_session import HybridDirectSession
from event_trigger.engine.first_command_input import model_view
from event_trigger.paths import SKILL_ROOT
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.skill.instruction_delivery import InstructionDelivery


class InitialSetupOrderTests(unittest.TestCase):
    def test_composed_setup_enables_transactions_before_first_observation(self):
        from support import EnvironmentDouble, System0Double
        from unittest.mock import Mock
        from event_trigger import bindings

        with TemporaryDirectory() as root:
            native, model = EnvironmentDouble(), System0Double()
            native.setup = Mock()
            model.conditioner.language_generation_receipt = dict(
                mode="etg_first", numeric_stride=1, scheduled_language=False
            )
            order = []
            step = model.step

            def enable():
                self.assertEqual(model.observations, [])
                order.append("enable_transactions")

            def infer(task, observation):
                self.assertEqual(order, ["enable_transactions"])
                order.append("first_observation")
                return step(task, observation)

            model.enable_transactional_subtask_commit = enable
            model.step = infer
            session = composition().HybridDirectSession(
                output=Path(root) / "episode",
                seed=0,
                episode_index=0,
                run_dir=Path(root),
                checkpoint=Path(root),
                progress_config=Path(root),
                system0_review_prefix=32,
                task_name="generic_transfer",
            )
            with (
                patch.object(bindings, "create_environment", return_value=native),
                patch.object(bindings, "create_system0", return_value=model),
                patch.object(
                    bindings,
                    "reset_system0",
                    side_effect=lambda model, index: model.reset(),
                ),
            ):
                packet = session.setup()
            self.assertEqual(order, ["enable_transactions", "first_observation"])
            self.assertEqual(model.inference_count, 1)
            self.assertEqual(len(model.observations), 1)
            self.assertEqual(len(model.pending_actions), 32)
            self.assertEqual(native.task.actuator_calls, [])
            self.assertEqual((native.task.take_action_cnt, model.step_count), (0, 0))
            self.assertTrue(packet["system0_proposal"]["proposal_id"])


class InitialGoalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = s = session_double(tmp.name)
        s._prepare_fresh_system0_proposal()
        for a in s.model.pending_actions:
            a[[6, 13]] = 1.0

    def packet(self):
        s = self.s
        s._next_event = dict(type="INITIAL_REVIEW", evidence={})
        packet = s.publish("initial")
        s._next_event = packet["supervisor_event"]
        with patch.object(HybridDirectSession, "publish", return_value=packet):
            return GraspMixSession.publish(s, "initial")

    def test_initial_packet_schema_and_instructions_defer_motion(self):
        packet = self.packet()
        self.assertTrue(packet["initial_goal_review"])
        ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        decision = dict(
            mode="keep_system0",
            reason="Initial canonical goal matches visible scene",
            press_arms=[],
        )
        response = ticket.bind(decision, packet)
        self.assertNotIn("assessment", response)
        self.assertNotIn("proposal_id", response)
        current = deepcopy(packet)
        projected = model_view(packet)
        self.assertNotIn("system0_proposal", projected)
        self.assertEqual(packet, current)
        projected["skill_route"] = dict(skill="robot-event-review")
        delivery = InstructionDelivery()
        first = delivery.prepare(projected, SKILL_ROOT)
        self.assertIn("# Initial goal confirmation", first["input_guide"])
        self.assertNotIn("robot-grasp-mix/gate.md", first["input_guide"])
        delivery.commit()
        later = deepcopy(projected)
        later.pop("initial_goal_review")
        second = delivery.prepare(later, SKILL_ROOT)
        self.assertIn("robot-grasp-mix/gate.md", second["input_guide"])
        self.assertIn(
            "Source: " + str(SKILL_ROOT / "context/eef_control.md"),
            second["input_guide"],
        )
        self.assertNotIn("# Public input contract", second["input_guide"])

    def test_initial_goal_approval_delegates_without_fabricating_assessment(self):
        s = self.s
        packet = self.packet()
        ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        response = ticket.bind(
            dict(mode="keep_system0", reason="Goal matches", press_arms=[]), packet
        )
        with patch.object(
            s, "run_until_event", return_value={"delegated": True}
        ) as run:
            s.run_mixed_keep(response)
        self.assertEqual(
            run.call_args.kwargs, dict(request_id=s.request_id, reason="Goal matches")
        )

    def test_initial_closing_and_goal_use_one_full_review(self):
        s = self.s
        s.model.pending_actions[5][6] = 0.6
        packet = self.packet()
        self.assertNotIn("initial_goal_review", packet)
        self.assertEqual(packet["mixed_control"]["goals"], {"left": "acquire"})
        self.assertNotIn("keep_system0", packet["allowed_decisions"])
        self.assertIn("system0_proposal", model_view(packet))
        ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        self.assertIn("assessment", ticket.branches["approve"]["properties"])
        self.assertEqual(s.task.actuator_calls, [])

    def test_initial_approval_runs_to_next_real_cue_without_approving_it(self):
        s = self.s
        packet = self.packet()
        ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        response = ticket.bind(
            dict(mode="keep_system0", reason="Goal matches", press_arms=[]), packet
        )
        with s.bind_operation_review(response):
            reply = s.run_mixed_keep(response)
        self.assertIsNone(reply["result"])
        self.assertEqual(s.task.take_action_cnt, 32)
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "INTERACTION_MIX_REVIEW"
        )
        self.assertEqual(s.action_reviews, [])
        self.assertEqual(
            s._mixed_grasp["goals"], {"left": "acquire", "right": "acquire"}
        )

    def test_flag_cannot_bypass_action_cue_or_later_step(self):
        s = self.s
        self.packet()
        response = dict(
            mode="keep_system0",
            request_id=s.request_id,
            reason="Goal matches",
            evidence=evidence(s),
        )
        s.current_event["closure_evidence"] = dict(releases=[dict(arm="left")])
        with self.assertRaisesRegex(ValueError, "without an action cue"):
            s.run_mixed_keep(response)
        s.current_event.pop("closure_evidence")
        s.task.take_action_cnt = 1
        with self.assertRaisesRegex(ValueError, "before motion"):
            s.run_mixed_keep(response)
