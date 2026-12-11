"""Only reviewed button intent enables prospective descent inspection."""

from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from support import (
    session_double,
    composed_tools_double,
    composition,
    assessment,
    mixed_response,
)
from event_trigger.engine.press_intent import descent_cues
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.io import ControllerContractError


class DeclaredButtonReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.s = s = session_double(temp.name, legacy_release_review=True)
        s.task.ownrobot.state[[6, 13]] = 0.0
        s.task.ownrobot.state[[2, 9]] = 0.1
        s.native.last_obs = s.native.observation()
        s._prepare_fresh_system0_proposal()
        for action in s.model.pending_actions:
            action[[6, 13]] = 0.0
            action[[2, 9]] = [0.09, 0.1]

    def declare(self, arms=("left",)):
        self.s._press_profile = dict(
            goal=self.s._operation_goal(),
            arms=arms,
            preparation_arms=("left", "right"),
            entry_step_id=0,
            outcome_verified=False,
        )

    def enter_with_real_packet(self):
        self.declare()
        s = self.s
        event = s._operation_event()
        del s.publish
        s._next_event = event
        s.publish("Declared button descent before execution")
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        return tools, ticket

    def assert_prefix_execution(self, steps):
        s = self.s
        tools, ticket = self.enter_with_real_packet()
        key = s.current_event["evidence"]["presses"][0]["key"]
        self.assertEqual(key, [s._chunk_serial, "left", "declared_button_descent"])
        actions = [a.copy() for a in list(s.model.pending_actions)[:steps]]
        proposal = s.packet["system0_proposal"]["proposal_id"]
        decision = dict(
            mode="approve",
            reason="Continue aligned button approach",
            steps=steps,
            assessment=assessment(),
            press_actions=None,
        )
        response = ticket.bind(decision, tools.request)
        self.assertEqual(response["proposal_id"], proposal)
        result = tools.act(tools.request["observation_path"], response)
        self.assertEqual(s.task.take_action_cnt, steps)
        np.testing.assert_array_equal(s.task.actuator_calls, actions)
        self.assertEqual(len(s._experience), steps)
        self.assertFalse(result["rollout_finished"])
        self.assertNotEqual(s.packet["system0_proposal"]["proposal_id"], proposal)
        self.assertEqual(s._mixed_grasp["goals"], {"left": "press"})

    def test_declared_button_approval_executes_exact_fourteen_command_prefix(self):
        self.assert_prefix_execution(14)

    def test_declared_button_approval_executes_exact_three_command_prefix(self):
        self.assert_prefix_execution(3)

    def test_declared_button_approval_executes_exact_seventeen_command_prefix(self):
        self.assert_prefix_execution(17)

    def test_public_load_starts_on_actual_ack_and_rejected_zero_ack_rolls_back(self):
        from event_trigger.policy_agent.robodojo.io import InputError

        s = self.s
        tools, ticket = self.enter_with_real_packet()
        response = ticket.bind(
            dict(
                mode="approve",
                reason="Approach",
                steps=2,
                assessment=assessment(),
                press_actions=None,
            ),
            tools.request,
        )
        tools.act(tools.request["observation_path"], response)
        before = s.task.take_action_cnt
        invalid = mixed_response(s, "approve", 1)
        invalid.update(press_actions={"left": "load"}, proposal_id="stale")
        with self.assertRaises(InputError):
            tools.act(tools.request["observation_path"], invalid)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertEqual(s._press_cycles(), {})
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        response = ticket.bind(
            dict(
                mode="approve",
                reason="Inspect this local attempt",
                steps=1,
                assessment=assessment(step=before),
                press_actions={"left": "load"},
            ),
            tools.request,
        )
        tools.act(tools.request["observation_path"], response)
        self.assertEqual(s.task.take_action_cnt, before + 1)
        self.assertEqual(s._press_cycles()["left"]["start"], before)
        self.assertEqual(s.packet["press_review"]["states"], {"left": "loading"})
        self.assertEqual(tools.request["press_review"], s.packet["press_review"])
        self.assertEqual(s.packet["mixed_control"]["press_stroke"]["acks"][0], before)
        self.assertEqual(s._acquired_grasp_arms, set())
        self.assertFalse(s._press_profile["outcome_verified"])

    def test_missing_host_press_key_cannot_request_actor_repair_or_execute(self):
        s = self.s
        tools, ticket = self.enter_with_real_packet()
        response = ticket.bind(
            dict(
                mode="approve",
                reason="Aligned approach",
                steps=3,
                assessment=assessment(),
                press_actions=None,
            ),
            tools.request,
        )
        del s.current_event["evidence"]["presses"][0]["key"]
        approved = deepcopy(s._approved_prefix_trends)
        with self.assertRaisesRegex(ControllerContractError, "Host presses cue"):
            tools.act(tools.request["observation_path"], response)
        self.assertEqual(s.task.actuator_calls, [])
        self.assertEqual(s._approved_prefix_trends, approved)

    def test_public_unload_then_alignment_cannot_erase_unresolved_attempt(self):
        from event_trigger.policy_agent.robodojo.io import InputError

        s = self.s
        tools, ticket = self.enter_with_real_packet()

        def act(phase, steps=1):
            t = DecisionTicket(
                tools.request, composition().tool_specs(hybrid_direct=True)
            )
            value = t.bind(
                dict(
                    mode="approve",
                    reason="Selected exact press phase",
                    steps=steps,
                    assessment=assessment(step=s.task.take_action_cnt),
                    press_actions={"left": phase},
                ),
                tools.request,
            )
            return tools.act(tools.request["observation_path"], value)

        def candidate(z):
            for action in s.model.pending_actions:
                action[2] = z
            s.publish("Fresh exact candidate at the same physical observation")
            tools._packet(dict(result=None, packet=s.packet))

        act("load", 3)
        candidate(0.10)
        act("unload", 2)
        cycle = deepcopy(s._press_cycles())
        self.assertEqual(
            (cycle["left"]["start"], cycle["left"]["low"], cycle["left"]["end"]),
            (0, 1, 4),
        )
        candidate(0.10)
        act("inspect")
        self.assertEqual(s._press_cycles(), cycle)
        candidate(0.08)
        before = s.task.take_action_cnt
        for mode in ("approve", "edit", "eef"):
            bad = mixed_response(s, mode, 1)
            bad.update(press_actions=None)
            bad["assessment"]["execution_status"] = "uncertain"
            if mode == "eef":
                bad["target"]["left"]["position"][2] = 0.08
            with self.subTest(mode=mode), self.assertRaises(InputError):
                tools.act(tools.request["observation_path"], bad)
            self.assertEqual(s.task.take_action_cnt, before)
            self.assertEqual(s._press_cycles(), cycle)
        good = mixed_response(s, "approve", 1)
        good.update(press_actions={"left": "retry_failed"})
        good["assessment"]["execution_status"] = "failed"
        tools.act(tools.request["observation_path"], good)
        self.assertEqual(s._press_cycles()["left"]["start"], before)
        self.assertEqual(s.task.take_action_cnt, before + 1)

    def test_attempt_survives_owner_switch_reclassification_but_not_next_occurrence(
        self,
    ):
        s = self.s
        tools, ticket = self.enter_with_real_packet()
        response = ticket.bind(
            dict(
                mode="approve",
                reason="Loading",
                steps=1,
                assessment=assessment(),
                press_actions={"left": "load"},
            ),
            tools.request,
        )
        tools.act(tools.request["observation_path"], response)
        cycles = deepcopy(s._press_cycles())
        s.owner = "gpt"
        s.owner_epoch += 1
        self.assertIsNone(s._mixed_grasp_scope())
        self.assertEqual(s._press_cycles(), cycles)
        s._press_profile["arms"] = ()
        self.assertEqual(s._press_arms(), {"left"})
        s._press_profile["goal"] = (99, s._operation_goal()[1])
        self.assertEqual(s._press_cycles(), {})
        self.assertEqual(s._press_arms(), set())

    def test_ordinary_downward_motion_without_button_declaration_has_no_press_cue(self):
        self.assertIsNone(self.s._operation_event())
        self.assertIsNone(self.s._mixed_grasp)
        self.assertEqual(self.s.task.take_action_cnt, 0)

    def test_verified_press_handback_cannot_execute_a_new_unclassified_press(self):
        s = self.s
        tools, ticket = self.enter_with_real_packet()

        def decide(value):
            t = DecisionTicket(
                tools.request, composition().tool_specs(hybrid_direct=True)
            )
            return tools.act(
                tools.request["observation_path"], t.bind(value, tools.request)
            )

        decide(
            dict(
                mode="approve",
                reason="Load the reviewed press",
                steps=1,
                assessment=assessment(),
                press_actions={"left": "load"},
            )
        )
        for action in s.model.pending_actions:
            action[2] = 0.105
        tools._packet(dict(result=None, packet=s.publish("Unloading candidate")))
        decide(
            dict(
                mode="approve",
                reason="Actual revealing retreat",
                steps=1,
                assessment=assessment(step=1),
                press_actions={"left": "unload"},
            )
        )
        for action in s.model.pending_actions:
            action[2] = 0.08
        tools._packet(dict(result=None, packet=s.publish("A fresh downward candidate")))
        before = s.task.take_action_cnt
        candidate = tools.request["system0_proposal"]["proposal_id"]
        queue = [a.copy() for a in s.model.pending_actions]
        result = decide(
            dict(
                mode="keep_system0",
                reason="Old effect is visually verified",
                steps=3,
                assessment=assessment(step=before),
                press_actuation_steps={"left": 1},
            )
        )
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertEqual(len(s.task.actuator_calls), before)
        np.testing.assert_array_equal(list(s.model.pending_actions), queue)
        self.assertEqual(result["system0_proposal"]["proposal_id"], candidate)
        self.assertEqual(result["mixed_control"]["entry_step_id"], before)
        self.assertIn("complete_subtask", result["allowed_decisions"])
        self.assertEqual(
            result["press_review"]["verified_outcome"]["press_actuation_steps"],
            {"left": 1},
        )
        self.assertTrue(s._press_profile["outcome_verified"])
        active = s._condition_summary()
        decide(
            dict(
                mode="complete_subtask",
                reason="Whole stage is complete; reject the unexecuted new press",
                entire_subtask_complete=True,
                requirements=[
                    dict(
                        description="Verified old effect and actual retreat complete the stage",
                        satisfied=True,
                    )
                ],
                completed=active["approved_completed_subtasks"]
                + [active["current_subtask"]],
            )
        )
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertTrue(
            any(
                e["event"] == "cancel_unexecuted_for_completion"
                for e in s.mixed_grasp_events
            )
        )

    def test_declared_button_enters_before_motion_with_exact_queue_unchanged(self):
        self.declare()
        before = [a.tolist() for a in self.s.model.pending_actions]
        inference = self.s.model.inference_count
        event = self.s._operation_event()
        self.assertEqual(event["evidence"]["presses"][0]["arm"], "left")
        self.assertEqual(self.s._mixed_grasp["goals"], {"left": "press"})
        self.assertEqual([a.tolist() for a in self.s.model.pending_actions], before)
        self.assertEqual(self.s.model.inference_count, inference)
        self.assertFalse(self.s.task.actuator_calls)
        self.assertFalse(self.s._press_profile["outcome_verified"])

    def test_other_arm_and_old_stage_declarations_cannot_enable_descent_review(self):
        self.declare(("right",))
        self.assertIsNone(self.s._operation_event())
        self.declare()
        self.s._press_profile["goal"] = ("prior stage", "Press button")
        self.assertIsNone(self.s._operation_event())

    def test_native_horizon_and_exact_approved_prefix_remain_authoritative(self):
        self.declare()
        self.s.model.pending_actions[0][2] = 0.1
        self.s.task.step_lim = 1
        self.assertIsNone(self.s._operation_event())
        self.s.task.step_lim = 100
        self.s._active_action_review = dict(
            source_chunk_serial=self.s._chunk_serial,
            executed_steps=0,
            requested_steps=3,
        )
        self.assertIsNone(self.s._operation_event())

    def test_grasp_and_held_object_release_keep_existing_pre_execution_rules(self):
        s = self.s
        s.task.ownrobot.state[[6, 13]] = 1.0
        s.native.last_obs = s.native.observation()
        event = s._operation_event()
        self.assertTrue(event["evidence"]["closures"] or event["evidence"]["trends"])
        self.assertEqual(set(s._mixed_grasp["goals"].values()), {"acquire"})
        s._mixed_grasp = None
        self.declare()
        s._acquired_grasp_arms.add("right")
        s.task.ownrobot.state[13] = 0.0
        s.native.last_obs = s.native.observation()
        s.model.pending_actions[0][13] = 1.0
        event = s._operation_event()
        self.assertEqual(s._mixed_grasp["goals"], {"left": "press", "right": "release"})
        self.assertTrue(event["evidence"]["releases"])
        self.assertFalse(s.task.actuator_calls)

    def test_sustained_short_prefix_ignores_jitter_and_later_descent(self):
        current = {"left": dict(position=[0, 0, 0.1])}
        trajectory = lambda z: [{"left": dict(position=[0, 0, height])} for height in z]
        self.assertTrue(
            descent_cues(current, trajectory([0.099, 0.098, 0.097]), {"left"})
        )
        for z in ([0.0999, 0.1001, 0.1], [0.1, 0.1, 0.1, 0.08], [0.1, 0.1, 0.08]):
            self.assertFalse(descent_cues(current, trajectory(z), {"left"}))
        self.assertFalse(descent_cues(current, trajectory([0.09]), set()))
