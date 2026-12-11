"""Actual engine/ticket checks for pre-ascent review and loaded confirmations."""

from copy import deepcopy
import unittest

import test_press_continuation as fixtures
from support import mixed_response, composed_tools_double, composition
from event_trigger.engine import press_lowpoint as low
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class PressLowPointTests(unittest.TestCase):
    def setUp(self):
        fixtures.PressContinuationTests.setUp(self)
        self.s.run_mixed_keep(fixtures.PressContinuationTests.response(self))
        s = self.s
        del s.publish
        s._next_event = deepcopy(s.current_event)
        s.publish("Current loaded low before any ascent")
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertIn("low_point", s.packet["press_review"])
        s._submission_event = lambda: (
            dict(type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 8
            else None
        )

    def response(self, decision="deepen", bundle=True):
        s = self.s
        r = mixed_response(
            s, "eef" if decision == "deepen" else "approve", 5 if bundle else 3
        )
        r["press_low_decision"] = decision
        r["press_actions"] = {"left": "load" if decision == "deepen" else "unload"}
        r["assessment"].update(execution_status="uncertain", intent_status="aligned")
        if decision == "deepen":
            r["target"]["left"]["position"][2] -= 0.012
            for i, arm in enumerate(("left", "right")):
                r["target"][arm]["gripper_closed"] = bool(s._grippers()[i] < 0.5)
            if bundle:
                r["press_retreat"] = dict(load_steps=3, distance_m=0.015)
        return r

    def execute(self, r):
        with self.s.bind_operation_review(r):
            return (
                self.s.run_mixed_correction(r)
                if r["mode"] in ("edit", "eef")
                else self.s.run_approved_policy(r)
            )

    def test_deepening_uncertain_result_confirms_only_after_reaching_target(self):
        s = self.s
        old = s._operation_goal()
        r = self.response()
        out = self.execute(r)
        self.assertEqual(s.task.take_action_cnt, 8)
        self.assertEqual(s._operation_goal(), old)
        receipt = out["packet"]["press_review"]["confirmed_press"]
        self.assertEqual(receipt["basis"], "reviewed_loading_execution")
        self.assertEqual(receipt["effect_ack"], 6)
        self.assertTrue(receipt["retreated"])
        self.assertFalse(receipt["native_success_inferred"])
        self.assertNotIn("low_point", out["packet"]["press_review"])
        self.assertIsNone(low.event(s))

    def test_visible_but_shallow_can_select_the_same_loading_operation(self):
        r = self.response()
        r["assessment"]["execution_status"] = "recovered"
        r["assessment"]["execution_evidence"] = (
            "Visible displacement; select adequate additional loading before retreat."
        )
        self.execute(r)
        self.assertEqual(low.confirmed(self.s)["basis"], "reviewed_loading_execution")

    def test_partial_target_or_tracking_failure_never_confirms_or_unloads(self):
        s = self.s
        execute = s.native.controller.execute

        def short(task, action):
            action = action.copy()
            action[2] += 0.006
            return execute(task, action)

        s.native.controller.execute = short
        self.execute(self.response())
        self.assertEqual(s.task.take_action_cnt, 6)
        self.assertIsNone(low.confirmed(s))
        self.assertFalse(s.segments[-1]["press_recovery"]["retreat_authorized"])
        self.assertEqual(low.window(s)["status"], "loading_failed")
        self.assertIn("low_point", s.packet["press_review"])

    def test_tracking_failure_with_an_ack_is_not_a_loading_confirmation(self):
        s = self.s
        execute = s.native.controller.execute

        def fail(task, action):
            status = execute(task, action)
            status["tracking_ok"] = False
            return status

        s.native.controller.execute = fail
        self.execute(self.response())
        self.assertEqual(s.task.take_action_cnt, 4)
        self.assertIsNone(low.confirmed(s))
        self.assertEqual(low.window(s)["status"], "loading_failed")

    def test_loading_without_retreat_retains_receipt_but_cannot_commit(self):
        self.s._submission_event = lambda: (
            dict(type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True)
            if self.s.task.take_action_cnt >= 6
            else None
        )
        self.execute(self.response(bundle=False))
        receipt = low.confirmed(self.s)
        self.assertEqual(receipt["basis"], "reviewed_loading_execution")
        self.assertFalse(receipt["retreated"])
        r = mixed_response(self.s, "keep_system0", 1)
        with self.assertRaises(ValueError):
            self.s._validate_interaction_handback(r)

    def test_visual_receipt_reused_after_actual_retreat_without_another_effect_field(
        self,
    ):
        s = self.s
        r = self.response("visual_confirmed")
        r["assessment"]["execution_status"] = "progressing"
        self.execute(r)
        self.assertEqual(low.confirmed(s)["basis"], "visual_displacement")
        self.assertTrue(low.confirmed(s)["retreated"])
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        branch = ticket.branches["keep_system0"]
        self.assertNotIn("press_actuation_steps", branch["properties"])
        r = mixed_response(s, "keep_system0", 1)
        r.pop("press_actuation_steps", None)
        r["evidence"] = dict(
            reason="Reuse the recorded low-point visual receipt.",
            observation_paths=[
                str(
                    s.output
                    / "observations"
                    / f"{s.observation_index - 1:04d}"
                    / "observation.json"
                )
            ],
        )
        self.assertIsNotNone(s._validate_interaction_handback(r))

    def test_same_text_successor_does_not_inherit_a_receipt(self):
        self.execute(self.response())
        self.s._operation_goal = lambda: (1, "same label")
        self.assertIsNone(low.confirmed(self.s))

    def test_deepening_cannot_shift_sideways_raise_or_change_other_arm(self):
        for arm, axis, delta in [
            ("left", 0, 0.01),
            ("left", 2, 0.02),
            ("right", 2, -0.01),
        ]:
            r = self.response()
            r["target"][arm]["position"][axis] += delta
            with self.assertRaises(ValueError):
                self.execute(r)
            self.assertEqual(self.s.task.take_action_cnt, 3)
            self.assertIsNone(low.confirmed(self.s))

    def test_disabled_loaded_review_cannot_use_loading_exception(self):
        self.s.task_name = "transfer"
        self.s.press_routine_config["enabled"] = False
        r = self.response()
        with self.assertRaises(ValueError):
            self.execute(r)

    def test_real_ticket_tool_route_binds_the_low_decision(self):
        s = self.s
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        r = self.response()
        decision = {
            k: v for k, v in r.items() if k in ticket.branches["eef"]["properties"]
        }
        bound = ticket.bind(decision, tools.request)
        tools.act(str(tools.observation_path), bound)
        self.assertEqual(low.confirmed(s)["basis"], "reviewed_loading_execution")

    def test_confirmation_survives_successor_arm_binding_but_is_not_inherited(self):
        from test_press_policy_trust import submit

        s = self.s
        self.execute(self.response())
        active = deepcopy(s._condition_summary())
        p = dict(
            schema="monitor.transition_candidate.v1",
            proposal_id="actual-next",
            from_committed_idx=active["committed_idx"],
            to_committed_idx=active["committed_idx"] + 1,
            from_subtask=active["current_subtask"],
            candidate_subtask=active["current_subtask"],
            same_text_event_allowed=True,
            memory_update=active["current_subtask"],
            memory_version=s.memory_version,
            completed_input=active["approved_completed_subtasks"]
            + [active["current_subtask"]],
        )
        s.model.conditioner.pending_transition = p
        s._submission_event = lambda: dict(
            type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True
        )
        s._next_event = s._submission_event()
        s.publish("Real same-label successor")
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        self.assertNotIn(
            "press_actuation_steps", ticket.branches["accept_transition"]["properties"]
        )
        assessment = mixed_response(s, "keep_system0", 1)["assessment"]
        decision = dict(
            mode="accept_transition",
            reason="Reuse the achieved loading receipt and accept the next occurrence.",
            entire_subtask_complete=True,
            requirements=[
                dict(
                    description="Reviewed loading completed and actual retreat recorded.",
                    satisfied=True,
                )
            ],
            completed=p["completed_input"],
            assessment=assessment,
            press_arms=["right"],
        )
        response = ticket.bind(decision, tools.request)
        before = s.task.take_action_cnt
        submit(s, tools, response)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertEqual(
            s._condition_summary()["committed_idx"], active["committed_idx"] + 1
        )
        self.assertEqual(s._press_profile["arms"], ("right",))
        self.assertFalse(s._press_profile["outcome_verified"])
        self.assertIsNone(low.confirmed(s))
        receipt = next(
            x for x in s.mixed_grasp_events if x["event"] == "interaction_handback"
        )
        self.assertEqual(
            receipt["press_confirmation"]["basis"], "reviewed_loading_execution"
        )
        self.assertEqual(receipt["press_actuation_steps"], {})
        import json

        commits = json.loads((s.output / "stage_commits.json").read_text())
        self.assertEqual(
            commits[-1]["evidence"]["press_confirmation"]["basis"],
            "reviewed_loading_execution",
        )

    def test_small_bob_or_transfer_is_not_a_press_review(self):
        s = self.s
        item = deepcopy(low.window(s)["items"][0])
        item["excursion_m"] = 0.003
        self.assertFalse(low._localized(s, item))
        item["excursion_m"] = 0.03
        old = deepcopy(s._experience)
        s._experience[-1]["after_eef"]["left"]["position"][0] += 0.1
        self.assertFalse(low._localized(s, item))
        s._experience = old

    def test_successful_loading_returns_at_completed_retreat_without_extra_motion(self):
        s = self.s
        reviews = len(s.reviews)
        published = []
        publish = s.publish

        def record(reason):
            published.append((s.task.take_action_cnt, reason))
            return publish(reason)

        s.publish = record
        s._submission_event = lambda: (
            dict(type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 12
            else None
        )
        before_history = len(s._policy_history)
        out = self.execute(self.response())
        self.assertEqual(s.task.take_action_cnt, 8)
        self.assertEqual(len(s.reviews), reviews + 1)
        self.assertEqual(published, [(8, "press_retreat_complete_review")])
        self.assertEqual(
            out["packet"]["supervisor_event"]["type"], "PRESS_RETREAT_COMPLETE_REVIEW"
        )
        self.assertEqual(
            [
                (h["source"], h["start_tick"], h["end_tick"])
                for h in s._policy_history[before_history:]
            ],
            [("GPT_ACTION", 3, 8)],
        )
        self.assertEqual(len(s._experience), 8)

    def test_held_successor_returns_once_after_loading_and_retreat_without_commit(self):
        s = self.s
        active = s._condition_summary()
        del s._submission_event
        proposal = dict(
            schema="monitor.transition_candidate.v1",
            proposal_id="held-next",
            from_committed_idx=active["committed_idx"],
            to_committed_idx=active["committed_idx"] + 1,
            from_subtask=active["current_subtask"],
            candidate_subtask=active["current_subtask"],
            same_text_event_allowed=True,
            memory_update=active["current_subtask"],
            memory_version=s.memory_version,
            completed_input=active["approved_completed_subtasks"]
            + [active["current_subtask"]],
        )
        s.model.conditioner.pending_transition = proposal
        s._announced_transition_ids.add("held-next")
        s.publish("Loaded press with already reviewed early successor")
        reviews = len(s.reviews)
        out = self.execute(self.response())
        self.assertEqual(s.task.take_action_cnt, 8)
        self.assertEqual(len(s.reviews), reviews + 1)
        self.assertEqual(
            out["packet"]["supervisor_event"]["type"], "SUBTASK_SUBMISSION_REVIEW"
        )
        self.assertEqual(
            s._condition_summary()["committed_idx"], active["committed_idx"]
        )
        self.assertTrue(out["packet"]["press_review"]["confirmed_press"]["retreated"])


class LowPointLifecycleTests(unittest.TestCase):
    setUp = PressLowPointTests.setUp
    response = PressLowPointTests.response
    execute = PressLowPointTests.execute

    def visual_edit(self, steps=5):
        r = mixed_response(self.s, "edit", steps)
        r.update(
            press_low_decision="visual_confirmed", press_actions={"left": "unload"}
        )
        r["assessment"].update(
            execution_status="progressing", intent_status="misaligned"
        )
        r["edit"]["left"]["delta_position"][2] = 0.004
        return r

    def test_all_offered_motion_modes_require_the_low_point_judgment(self):
        tools = composed_tools_double(self.s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        for mode in ("approve", "edit", "eef"):
            branch = ticket.branches[mode]
            self.assertIn("press_low_decision", branch["required"])
            self.assertIn(
                "visual_confirmed", branch["properties"]["press_low_decision"]["enum"]
            )
        r = self.visual_edit()
        r.pop("press_low_decision")
        with self.assertRaises(ValueError):
            self.execute(r)
        self.assertEqual(self.s.task.take_action_cnt, 3)
        self.assertIsNone(low.confirmed(self.s))

    def test_visual_edit_records_effect_and_returns_after_selected_retreat(self):
        s = self.s
        before = len(s.reviews)
        published = []
        publish = s.publish

        def record(reason):
            published.append(s.task.take_action_cnt)
            return publish(reason)

        s.publish = record
        s._submission_event = lambda: (
            dict(type="SUBTASK_SUBMISSION_REVIEW", layer="SUBTASK", blocking=True)
            if s.task.take_action_cnt >= 12
            else None
        )
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        r = self.visual_edit()
        decision = {
            k: v for k, v in r.items() if k in ticket.branches["edit"]["properties"]
        }
        response = ticket.bind(decision, tools.request)
        tools.act(str(tools.observation_path), response)
        self.assertEqual(published, [8])
        self.assertEqual(len(s.reviews), before + 1)
        receipt = low.confirmed(s)
        self.assertEqual(receipt["effect_ack"], 3)
        self.assertAlmostEqual(receipt["low_z"]["left"], 0.07)
        self.assertEqual(receipt["basis"], "visual_displacement")
        self.assertTrue(receipt["retreated"])
        self.assertFalse(s._press_profile["routine_manual"])
        self.assertNotIn("low_point", s.packet["press_review"])
        self.assertEqual(
            [
                (h["source"], h["start_tick"], h["end_tick"])
                for h in s._policy_history[-1:]
            ],
            [("GPT_ACTION", 3, 8)],
        )

    def test_preparation_edit_does_not_leave_a_pending_low(self):
        r = self.visual_edit(1)
        r["press_low_decision"] = "preparation"
        self.execute(r)
        self.assertEqual(low.window(self.s)["status"], "reviewed")
        self.assertIsNone(low.confirmed(self.s))
        self.assertNotIn("low_point", self.s.packet["press_review"])

    def test_visual_eef_preserves_its_receipt_and_resumes(self):
        r = mixed_response(self.s, "eef", 3)
        r.update(
            press_low_decision="visual_confirmed", press_actions={"left": "unload"}
        )
        r["assessment"].update(
            execution_status="progressing", intent_status="misaligned"
        )
        r["target"]["left"]["position"][2] += 0.012
        self.execute(r)
        self.assertEqual(self.s.task.take_action_cnt, 6)
        self.assertTrue(low.confirmed(self.s)["retreated"])
        self.assertFalse(self.s._press_profile["routine_manual"])

    def test_visual_correction_tracking_failure_does_not_resume(self):
        s = self.s
        execute = s.native.controller.execute

        def fail(task, action):
            result = execute(task, action)
            result["tracking_ok"] = False
            return result

        s.native.controller.execute = fail
        self.execute(self.visual_edit())
        self.assertEqual(s.task.take_action_cnt, 4)
        self.assertTrue(s._press_profile["routine_manual"])
        self.assertEqual(low.confirmed(s)["basis"], "visual_displacement")

    def test_a_real_progress_event_interrupts_confirmed_edit_continuation(self):
        s = self.s
        s._submission_event = lambda: None
        s._progress_event = lambda: dict(
            type="PROGRESS_DECLINE_REVIEW", layer="SUBTASK", blocking=True
        )
        out = self.execute(self.visual_edit())
        self.assertEqual(s.task.take_action_cnt, 8)
        self.assertIn("PROGRESS_DECLINE_REVIEW", str(out["packet"]["supervisor_event"]))

    def test_expired_unjudged_low_restores_outcome_routes_without_success(self):
        s = self.s
        pending = deepcopy(low.window(s))
        r = self.visual_edit()
        r["press_low_decision"] = "preparation"
        self.execute(r)
        s._press_profile["low_review"] = pending
        packet = deepcopy(s.packet)
        packet["allowed_decisions"] = [
            "approve",
            "edit",
            "eef",
            "complete_subtask",
            "accept_transition",
        ]
        low.attach(s, packet)
        self.assertEqual(low.window(s)["status"], "retreated_unresolved")
        self.assertNotIn("low_point", packet["press_review"])
        self.assertIn("complete_subtask", packet["allowed_decisions"])
        self.assertIn("accept_transition", packet["allowed_decisions"])
        self.assertIsNone(low.confirmed(s))

    def test_delayed_receipt_uses_actual_effect_pose_and_rejected_edit_rolls_back(self):
        s = self.s
        r = self.visual_edit()
        with self.assertRaises(ValueError):
            with s.bind_operation_review(r):
                raise ValueError("Unsubmitted correction")
        self.assertIsNone(low.confirmed(s))
        self.assertEqual(low.window(s)["status"], "awaiting_decision")
        current = deepcopy(low.window(s))
        self.execute(r)
        low._confirm(s, current, "visual_displacement", 3)
        self.assertAlmostEqual(low.confirmed(s)["low_z"]["left"], 0.07)
        self.assertTrue(low.confirmed(s)["retreated"])

    def test_confirmed_prefix_can_finish_loading_but_cannot_repeat_a_press(self):
        from event_trigger.engine.press_cycles import validate

        s = self.s
        packet = deepcopy(s.packet)
        trajectory = packet["system0_proposal"]["eef_trajectory"]
        # Measured EEF lags a commanded reversal: remaining loading is still
        # this stroke. Exercise both phase declarations through the real guard.
        for row, z in zip(trajectory, [0.067, 0.068, 0.072, 0.080]):
            row["left"]["position"][2] = z
        for phase in ("load", "unload"):
            r = self.response("visual_confirmed")
            r["steps"] = 4
            r["press_actions"] = {"left": phase}
            validate(s._press_cycles(), packet, r)
            trajectory[4]["left"]["position"][2] = 0.070
            r["steps"] = 5
            with self.assertRaises(ValueError):
                validate(s._press_cycles(), packet, r)
        # Ordinary/unverified unload keeps its original guard.
        r.pop("press_low_decision")
        r["steps"] = 4
        with self.assertRaises(ValueError):
            validate(s._press_cycles(), packet, r)

    def test_visual_approve_keeps_explicit_observation_endpoint(self):
        s = self.s
        r = self.response("visual_confirmed")
        r["steps"] = 1
        r["assessment"]["execution_status"] = "progressing"
        self.execute(r)
        self.assertEqual(s.task.take_action_cnt, 4)
        self.assertEqual(s.action_reviews[-1]["requested_steps"], 1)
        self.assertIsNotNone(low.confirmed(s))


if __name__ == "__main__":
    unittest.main()
