"""Behavioral window boundaries; only synthetic robot commands and declared goals."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from support import composition, evidence, mixed_response, session_double, tools_double
from event_trigger.engine.grasp_mix import GraspMixSession
from event_trigger.engine.hybrid_session import HybridDirectSession, system0_decisions
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class InteractionWindowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = session_double(tmp.name, legacy_release_review=True)

    def candidate(self, left=0.08, right=0.08, z=0.01):
        s = self.s
        s.task.ownrobot.state[[6, 13]] = [left, right]
        s.task.ownrobot.state[[2, 9]] = z
        s.task.take_action_cnt = s.model.step_count = 1
        s.native.last_obs = s.native.observation()
        s._prepare_fresh_system0_proposal()
        for action in s.model.pending_actions:
            action[[6, 13]] = [left, right]
            action[[2, 9]] = z

    def publish(self):
        s = self.s
        s._next_event = s._operation_event()
        return s.publish("synthetic interaction")

    def stage_review(self):
        self.s._next_event = dict(
            type="PROGRESS_STAGNATION_REVIEW", layer="SUBTASK", blocking=True
        )
        return self.s.publish("synthetic stage outcome review")

    def test_ordinary_open_and_closed_descent_never_opens_a_window(self):
        self.candidate()
        for opening in (0.0, 0.3, 1.0):
            self.s.task.ownrobot.state[[6, 13]] = opening
            self.s.native.last_obs = self.s.native.observation()
            for a in self.s.model.pending_actions:
                a[[6, 13]], a[[2, 9]] = opening, -0.05
            self.assertIsNone(self.s._operation_event())

    def test_held_release_has_one_window_and_never_rearms_from_a_future_opening(self):
        self.candidate()
        s = self.s
        s._acquired_grasp_arms.add("left")
        for i, a in enumerate(s.model.pending_actions):
            a[6] = 0.17 if i == 0 else 0.914 if i < 26 else 0.886
            a[2] = -0.01
        for _ in range(3):
            self.assertEqual(s._operation_event()["type"], "INTERACTION_MIX_REVIEW")
            self.assertEqual(s._mixed_grasp["goals"], {"left": "release"})
            self.assertEqual(s._acquired_grasp_arms, {"left"})
            self.assertEqual(s._released_grasp_arms, {})
        self.assertEqual(len(s.mixed_grasp_events), 1)
        self.assertEqual(s.task.actuator_calls, [])

    def test_executed_release_remains_guarded_but_fresh_close_in_same_stage_is_reviewed(
        self,
    ):
        self.candidate()
        s = self.s
        s._acquired_grasp_arms.add("left")
        action = s.task.ownrobot.get_qpos()
        action[6] = 0.914
        s.task.ownrobot.state[:] = action
        s.native.last_obs = s.native.observation()
        with patch.object(HybridDirectSession, "_append_native_row"):
            s._append_native_row(dict(action=action))
        self.assertNotIn("left", s._acquired_grasp_arms)
        for a in s.model.pending_actions:
            a[6] = 0.886
        self.assertIsNone(s._operation_event())
        s.model.pending_actions[-1][6] = 0.49
        event = s._operation_event()
        self.assertEqual(event["type"], "INTERACTION_MIX_REVIEW")
        self.assertEqual(s._mixed_grasp["goals"], {"left": "acquire"})
        self.assertEqual(s.task.actuator_calls, [])

    def test_first_empty_hand_trend_stays_early_without_a_half_closed_crossing(self):
        self.candidate(left=1.0)
        self.s.model.pending_actions[-1][6] = 0.957
        event = self.s._operation_event()
        self.assertEqual(event["evidence"]["trends"][0]["action_offset"], 31)
        self.assertEqual(self.s._mixed_grasp["goals"], {"left": "acquire"})

    def test_reviewed_press_closing_preparation_on_either_arm_never_opens_acquisition(
        self,
    ):
        self.candidate(left=1.0, right=1.0)
        s = self.s
        s._press_profile = dict(
            goal=s._operation_goal(),
            arms=("right",),
            preparation_arms=("left", "right"),
        )
        for opening in (0.978, 0.49, 0.0):
            with self.subTest(opening=opening):
                for action in s.model.pending_actions:
                    action[[6, 13]] = opening
                self.assertIsNone(s._operation_event())
                self.assertIsNone(s._mixed_grasp)
                self.assertEqual(s.task.actuator_calls, [])

    def test_isolated_press_jitter_and_tracking_offset_do_not_open_window(self):
        self.candidate(left=1.0, right=1.0)
        s = self.s
        s._press_profile = dict(goal=s._operation_goal(), arms=("left", "right"))
        for drops in ([0.0006, -0.0005, 0.0007, 0.0, 0.0005], [0.0015] * 5):
            with self.subTest(drops=drops):
                for action in s.model.pending_actions:
                    action[[2, 9]] = 0.01
                for action, drop in zip(s.model.pending_actions, drops):
                    action[[2, 9]] = 0.01 - drop
                before = [a.copy() for a in s.model.pending_actions]
                self.assertIsNone(s._operation_event())
                self.assertIsNone(s._mixed_grasp)
                self.assertTrue(
                    all(
                        np.array_equal(a, b)
                        for a, b in zip(before, s.model.pending_actions)
                    )
                )
        self.assertEqual(s.task.actuator_calls, [])
        self.assertEqual(s.model.inference_count, 1)

    def test_press_closing_exemption_expires_with_the_reviewed_stage(self):
        self.candidate(left=1.0, right=1.0)
        s = self.s
        s._press_profile = dict(goal=(0, "previous stage"), arms=("right",))
        s.model.pending_actions[-1][6] = 0.49
        self.assertIsNotNone(s._operation_event())
        self.assertEqual(s._mixed_grasp["goals"], {"left": "acquire"})

    def test_press_declaration_retires_a_preexisting_preparation_window_without_motion(
        self,
    ):
        self.candidate(left=1.0, right=1.0)
        s = self.s
        for action in s.model.pending_actions:
            action[[6, 13]] = 0.95
        packet = self.publish()
        self.assertEqual(
            s._mixed_grasp["goals"], {"left": "acquire", "right": "acquire"}
        )
        with patch.object(HybridDirectSession, "publish", return_value=packet):
            GraspMixSession.publish(s, "Identify the current press operation")
        with s.bind_operation_review(
            dict(
                mode="approve",
                request_id=s.request_id,
                press_arms=["right"],
                press_preparation_arms=["left", "right"],
            )
        ):
            self.assertIsNone(s._operation_event())
        self.assertIsNone(s._mixed_grasp)
        self.assertEqual(s._acquired_grasp_arms, set())
        self.assertEqual(s.task.actuator_calls, [])

    def test_executed_press_stays_reviewable_during_a_nondescending_candidate(self):
        self.candidate(left=1.0, right=0.0)
        s = self.s
        s._press_profile = dict(goal=s._operation_goal(), arms=("right",))
        s.model.pending_actions[0][9] = 0.0
        self.stage_review()
        s._mixed_grasp["press_motion"]["right"]["descended"] = True
        for action in s.model.pending_actions:
            action[9] = 0.02
        self.assertIsNotNone(s._operation_event())
        self.assertEqual(s._mixed_grasp["goals"], {"right": "press"})

    def test_acquired_press_hand_opening_keeps_its_release_review(self):
        self.candidate(left=0.0, right=0.0)
        s = self.s
        s._acquired_grasp_arms.add("right")
        s._press_profile = dict(goal=s._operation_goal(), arms=("right",))
        s.model.pending_actions[0][13] = 1.0
        self.assertIsNotNone(s._operation_event())
        self.assertEqual(s._mixed_grasp["goals"], {"right": "release"})

    def test_release_during_an_executed_press_preserves_both_obligations(self):
        self.candidate(left=0.0, right=0.0)
        s = self.s
        s._acquired_grasp_arms.add("right")
        s._press_profile = dict(goal=s._operation_goal(), arms=("right",))
        s.model.pending_actions[0][9] = 0.0
        self.stage_review()
        phase = s._mixed_grasp["press_motion"]["right"]
        phase["descended"] = True
        s._mixed_grasp["goals"]["left"] = "acquire"
        for action in s.model.pending_actions:
            action[9] = 0.01
            action[13] = 1.0
        self.publish()
        self.assertEqual(
            s._mixed_grasp["goals"], {"right": "release", "left": "acquire"}
        )
        self.assertIs(s._mixed_grasp["press_motion"]["right"], phase)
        self.assertIn("right", s.packet["mixed_control"]["release_handback_options"])
        s.task.take_action_cnt += 1
        s._mixed_grasp["release_handback_options"]["right"] = ["released"]
        self.assertNotIn(
            "keep_system0",
            system0_decisions({}, grasp=s._mixed_grasp, step_id=s.task.take_action_cnt),
        )
        packet = s.packet
        with patch.object(HybridDirectSession, "publish", return_value=packet):
            packet = GraspMixSession.publish(
                s, "Both interaction obligations remain visible"
            )
        self.assertEqual(
            packet["mixed_control"]["press_motion"]["right"],
            dict(descended=True, retreated=False),
        )
        with self.assertRaisesRegex(ValueError, "descent followed by retreat"):
            s._validate_interaction_handback(mixed_response(s, "keep_system0"))

    def test_release_with_press_motion_does_not_start_task_outcome_review(self):
        self.candidate(left=0.0, right=0.0)
        s = self.s
        s._acquired_grasp_arms.add("right")
        s._press_profile = dict(goal=s._operation_goal(), arms=("right",))
        s.model.pending_actions[0][9] = 0.0
        s.model.pending_actions[0][13] = 1.0
        self.publish()
        self.assertEqual(s._mixed_grasp["goals"], {"right": "release"})
        self.assertNotIn("right", s._mixed_grasp["press_motion"])

    def test_new_semantic_occurrence_rearms_released_hand_before_full_closure(self):
        self.candidate(left=1.0)
        s = self.s
        s._released_grasp_arms["left"] = (0, "earlier occurrence")
        s.model.pending_actions[-1][6] = 0.957
        self.assertIsNotNone(s._operation_event())
        self.assertNotIn("left", s._released_grasp_arms)

    def test_press_receipt_needs_retreat_and_repeated_intent_cannot_erase_it(self):
        self.candidate(left=0.0)
        s = self.s
        # This receipt test has no new grasp. Independent closing is exercised
        # by test_mixed_press_grasp instead of being implicitly suppressed.
        s.model.fixed_openings = 0.0
        s._press_profile = dict(goal=s._operation_goal(), arms=("left",))
        s.model.pending_actions[0][2] = 0.005
        packet = self.stage_review()
        self.assertEqual(s._mixed_grasp["goals"], {"left": "press"})
        self.assertNotIn("keep_system0", packet["allowed_decisions"])
        s.run_approved_policy(mixed_response(s, "approve", 1))
        self.assertTrue(s._mixed_grasp["press_motion"]["left"]["descended"])
        self.assertNotIn("keep_system0", s.packet["allowed_decisions"])
        response = mixed_response(s, "eef", 1)
        response["target"]["left"]["position"][2] = 0.01
        response["target"]["left"]["gripper_closed"] = True
        response["target"]["right"]["gripper_closed"] = True
        s.run_mixed_correction(response)
        self.assertTrue(s._mixed_grasp["press_motion"]["left"]["retreated"])
        self.assertIn("keep_system0", s.packet["allowed_decisions"])
        response = mixed_response(s, "keep_system0")
        response["evidence"] = evidence(s)
        response["press_actuation_steps"] = {"left": 2}
        before = deepcopy(s._condition_summary())
        with patch.object(s, "run_until_event", return_value={"delegated": True}):
            s.run_mixed_keep(response)
        self.assertIsNone(s._mixed_grasp)
        self.assertNotIn("left", s._acquired_grasp_arms)
        self.assertEqual(s._condition_summary(), before)
        for a in s.model.pending_actions:
            a[[6, 13]] = s._grippers()
            a[[2, 9]] = [0.01, 0.01]
        self.assertIsNone(s._operation_event())
        s.model.pending_actions[0][2] = 0.005
        self.assertEqual(s._operation_event()["evidence"]["presses"][0]["arm"], "left")
        self.assertTrue(s._press_profile["outcome_verified"])
        self.assertEqual(s._mixed_grasp["goals"], {"left": "press"})
        self.stage_review()
        self.assertTrue(s._press_profile["outcome_verified"])
        self.assertEqual(s._condition_summary(), before)

    def test_contact_and_retreat_cannot_close_press_without_actual_actuation_receipt(
        self,
    ):
        self.candidate(left=0.0)
        s = self.s
        s._press_profile = dict(goal=s._operation_goal(), arms=("left",))
        s.model.pending_actions[0][2] = 0.005
        self.stage_review()
        s.run_approved_policy(mixed_response(s, "approve", 1))
        response = mixed_response(s, "eef", 1)
        response["target"]["left"]["position"][2] = 0.01
        response["target"]["left"]["gripper_closed"] = True
        s.run_mixed_correction(response)
        before = (
            s.task.take_action_cnt,
            deepcopy(s._condition_summary()),
            deepcopy(s._mixed_grasp),
            s.model.inference_count,
        )
        for receipt in ({}, {"left": 1}, {"left": 4}, {"left": True}, {"right": 2}):
            with self.subTest(receipt=receipt):
                response = mixed_response(s, "keep_system0")
                response["press_actuation_steps"] = receipt
                with self.assertRaises(ValueError):
                    s.run_mixed_keep(response)
                self.assertEqual(
                    (
                        s.task.take_action_cnt,
                        s._condition_summary(),
                        s._mixed_grasp,
                        s.model.inference_count,
                    ),
                    before,
                )
        ticket = DecisionTicket(s.packet, composition().tool_specs(hybrid_direct=True))
        schema = ticket.branches["keep_system0"]["properties"]["press_actuation_steps"]
        self.assertEqual(
            [set(b["properties"]) for b in schema["anyOf"]],
            [{"left"}, {"right"}, {"left", "right"}],
        )
        self.assertEqual(
            schema["anyOf"][0]["properties"]["left"],
            dict(type="integer", minimum=2, maximum=3),
        )

    def test_press_assignment_is_per_arm_and_expires_on_stage_change(self):
        self.candidate()
        s = self.s
        s._press_profile = dict(goal=s._operation_goal(), arms=("right",))
        s.model.pending_actions[0][2] = 0.0
        self.assertIsNone(s._operation_event())
        s._press_profile["goal"] = (0, "previous goal")
        s.model.pending_actions[0][9] = 0.0
        self.assertIsNone(s._operation_event())

    def test_press_metadata_binds_in_existing_turn_and_invalid_response_rolls_back(
        self,
    ):
        self.candidate()
        s = self.s
        packet = self.publish()
        # Exercise production publishing, then the actual host tool boundary.
        with patch.object(HybridDirectSession, "publish", return_value=packet):
            packet = GraspMixSession.publish(s, "initial operation review")
        self.assertEqual(packet["operation_review"]["target"], "current_subtask")
        ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        raw = mixed_response(s, "keep_system0")
        decision = {k: raw[k] for k in ("mode", "reason", "assessment")}
        decision["press_arms"] = ["left"]
        bound = ticket.bind(decision, packet)
        tools = tools_double(s)
        with patch.object(
            s, "run_mixed_keep", side_effect=ValueError("invalid candidate")
        ):
            with self.assertRaises(composition().InputError):
                tools.act(str(tools.observation_path), bound)
        self.assertIsNone(s._press_profile)
        with s.bind_operation_review(bound):
            self.assertEqual(s._press_arms(), {"left"})
        self.assertEqual(s.task.actuator_calls, [])
        self.assertEqual(s.model.inference_count, 1)

    def test_successor_press_assignment_uses_actual_next_occurrence(self):
        self.candidate()
        s = self.s
        self.publish()
        idx, text = s._operation_goal()
        s.awaiting_successor = dict(
            proposal=dict(to_committed_idx=idx + 1, candidate_subtask=text)
        )
        s.packet["operation_review"] = s.operation_review_request()
        with s.bind_operation_review(
            dict(mode="handoff", request_id=s.request_id, press_arms=["left"])
        ):
            self.assertEqual(s._press_profile["goal"], (idx + 1, text))
            self.assertEqual(s._press_arms(), set())
            s.model._latest_progress_condition.planner_committed_idx += 1
            self.assertEqual(s._press_arms(), {"left"})

    def test_held_object_release_is_still_reviewed_alongside_press(self):
        self.candidate(left=0.0, right=0.0)
        s = self.s
        s._acquired_grasp_arms.add("left")
        s._press_profile = dict(goal=s._operation_goal(), arms=("right",))
        s.model.pending_actions[0][6] = 0.95
        s.model.pending_actions[0][9] = 0.0
        self.publish()
        self.assertEqual(s._mixed_grasp["goals"], {"left": "release", "right": "press"})

    def test_post_execution_value_error_is_not_an_actor_retry(self):
        self.candidate()
        s = self.s
        self.publish()
        tools = tools_double(s)

        def executed_then_failed(response):
            s.task.take_action_cnt += 1
            raise ValueError("Synthetic failure after an ACK")

        with patch.object(s, "run_mixed_keep", side_effect=executed_then_failed):
            with self.assertRaises(ValueError) as caught:
                tools.act(
                    str(tools.observation_path), mixed_response(s, "keep_system0")
                )
        self.assertNotIsInstance(caught.exception, composition().InputError)

    def test_discarded_suffix_cannot_create_a_press_window(self):
        self.candidate(left=0.0)
        s = self.s
        s._press_profile = dict(goal=s._operation_goal(), arms=("left",))
        s.model.pending_actions[1][2] = 0.005
        self.publish()
        self.assertIsNone(s._mixed_grasp)
        original_step = s.model.step

        def flat_replan(task, obs):
            if not s.model.pending_actions:
                s.model.pending_actions.extend(
                    task.ownrobot.get_qpos().copy() for _ in range(32)
                )
                s.model.inference_count += 1
            return original_step(task, obs)

        s.model.step = flat_replan
        # Let the runtime stop after several ordinary delegated ACKs. An
        # erroneous scope would instead return immediately after the prefix.
        s.task.step_lim = 5
        s._finish = lambda *args, **kwargs: {"reason": "synthetic horizon"}
        s.run_approved_policy(mixed_response(s, "approve", 1))
        self.assertIsNone(s._mixed_grasp)
        self.assertEqual(s.mixed_grasp_events, [])
        self.assertEqual(s.task.take_action_cnt, 5)
        self.assertTrue(all(a[2] == np.float32(0.01) for a in s.task.actuator_calls))

    def test_sub_deadband_steps_accumulate_into_actual_descent_and_retreat(self):
        self.candidate(left=0.0)
        s = self.s
        s._press_profile = dict(goal=s._operation_goal(), arms=("left",))
        s.model.pending_actions[0][2] = 0.005
        self.stage_review()
        with patch.object(HybridDirectSession, "_append_native_row"):
            for z in np.r_[
                np.linspace(0.01, 0.005, 101)[1:], np.linspace(0.005, 0.015, 201)[1:]
            ]:
                s.task.ownrobot.state[2] = z
                s.task.take_action_cnt += 1
                s.native.last_obs = s.native.observation()
                s._append_native_row(dict(action=s.task.ownrobot.get_qpos()))
        phase = s._mixed_grasp["press_motion"]["left"]
        self.assertTrue(phase["descended"])
        self.assertTrue(phase["retreated"])
