"""Release scheduling and handback use actor facts plus actual command ACKs."""

from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from support import composition, evidence, mixed_response, session_double
from event_trigger.engine.hybrid_session import HybridDirectSession, requires_action_prefix
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


class ReleaseWindowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = s = session_double(tmp.name, legacy_release_review=True)
        s.task.take_action_cnt = s.model.step_count = 1
        s.task.ownrobot.state[[6, 13]] = [0.08, 1.0]
        s.native.last_obs = s.native.observation()
        s._prepare_fresh_system0_proposal()
        for a in s.model.pending_actions:
            a[[6, 13]] = [0.08, 1.0]
        s._acquired_grasp_arms.add("left")

    def enter(self):
        s = self.s
        s.model.pending_actions[13][6] = 0.11
        s.model.pending_actions[28][6] = 0.8
        s._next_event = s._operation_event()
        return s.publish("release window")

    def test_opens_before_any_action_with_earlier_onset_and_no_hidden_state(self):
        s = self.s
        packet = self.enter()
        row = packet["supervisor_event"]["evidence"]["releases"][0]
        self.assertEqual(
            (row["action_offset"], row["opening_crossing_offset"]), (13, 28)
        )
        self.assertTrue(requires_action_prefix(packet["supervisor_event"]))
        self.assertEqual(packet["mixed_control"]["goals"], {"left": "release"})
        self.assertNotIn("keep_system0", packet["allowed_decisions"])
        self.assertEqual(s.task.actuator_calls, [])
        self.assertEqual(s._acquired_grasp_arms, {"left"})

    def test_empty_opening_closed_jitter_and_out_of_horizon_release_ignored(self):
        s = self.s
        s.model.pending_actions[0][13] = 1.0
        s.model.pending_actions[0][6] = 0.11
        self.assertIsNone(s._operation_event())
        s.model.pending_actions[28][6] = 0.8
        s.task.step_lim = s.task.take_action_cnt + 28
        self.assertIsNone(s._operation_event())
        s.task.step_lim += 1
        self.assertIsNotNone(s._operation_event())

    def test_opening_ack_keeps_window_until_visual_handback(self):
        s = self.s
        self.enter()
        action = s.task.ownrobot.get_qpos()
        action[6] = 0.8
        s.task.ownrobot.state[:] = action
        s.task.take_action_cnt += 1
        s.native.last_obs = s.native.observation()
        with patch.object(HybridDirectSession, "_append_native_row"):
            s._append_native_row(dict(action=action))
        self.assertNotIn("left", s._acquired_grasp_arms)
        self.assertEqual(s._mixed_grasp["goals"], {"left": "release"})
        for a in s.model.pending_actions:
            a[6] = 0.8
        s._next_event = s._operation_event()
        packet = s.publish("after opening")
        self.assertEqual(len(s.mixed_grasp_events), 1)
        ticket = DecisionTicket(packet, composition().tool_specs(hybrid_direct=True))
        decision = {
            k: mixed_response(s, "keep_system0")[k]
            for k in ("mode", "reason", "assessment", "steps")
        }
        decision["release_outcomes"] = {"left": "released"}
        response = ticket.bind(decision, packet)
        with patch.object(s, "run_until_event", return_value={"delegated": True}):
            s.run_mixed_keep(response)
        self.assertIsNone(s._mixed_grasp)
        self.assertNotIn("left", s._acquired_grasp_arms)

    def test_release_cannot_be_declared_from_candidate_alone(self):
        s = self.s
        self.enter()
        s.task.take_action_cnt += 1
        s.publish("new physical observation without opening")
        response = mixed_response(s, "keep_system0")
        response.update(evidence=evidence(s), release_outcomes={"left": "released"})
        with self.assertRaisesRegex(ValueError, "actual opening"):
            s.run_mixed_keep(response)
        self.assertIsNotNone(s._mixed_grasp)

    def test_cancelled_release_can_handback_held_and_later_rearm(self):
        s = self.s
        self.enter()
        s.task.take_action_cnt += 1
        for a in s.model.pending_actions:
            a[6] = 0.08
        s.publish("changed candidate still holding")
        response = mixed_response(s, "keep_system0")
        response.update(evidence=evidence(s), release_outcomes={"left": "retained"})
        with patch.object(s, "run_until_event", return_value={"delegated": True}):
            s.run_mixed_keep(response)
        self.assertIsNone(s._mixed_grasp)
        self.assertIn("left", s._acquired_grasp_arms)
        for a in s.model.pending_actions:
            a[[6, 13]] = [0.08, 1.0]
        self.enter()
        self.assertEqual(s._mixed_grasp["goals"], {"left": "release"})

    def test_release_and_other_arm_acquisition_share_one_window(self):
        s = self.s
        s.model.pending_actions[0][13] = 0.4
        self.enter()
        self.assertEqual(
            s._mixed_grasp["goals"], {"left": "release", "right": "acquire"}
        )
        for _ in range(3):
            s._operation_event()
        self.assertEqual(len(s.mixed_grasp_events), 1)

    def test_stage_intent_update_does_not_reclassify_release(self):
        s = self.s
        packet = self.enter()
        packet["operation_review"] = {"target": "current_subtask"}
        with s.bind_operation_review(
            dict(mode="approve", request_id=s.request_id, press_arms=[])
        ):
            self.assertEqual(s._mixed_grasp["goals"], {"left": "release"})

    def test_exact_prefix_ack_and_replan_keep_one_release_window(self):
        s = self.s
        self.enter()
        expected = s.model.pending_actions[0].copy()
        s.run_approved_policy(mixed_response(s, "approve", 1))
        self.assertEqual(s.task.actuator_calls[0].tolist(), expected.tolist())
        self.assertEqual(s.task.take_action_cnt, 2)
        self.assertEqual(s._mixed_grasp["goals"]["left"], "release")
        self.assertEqual(len(s.mixed_grasp_events), 1)
        self.assertEqual(s.action_reviews[-1]["executed_steps"], 1)

    def test_handback_schema_excludes_both_impossible_release_outcomes(self):
        s = self.s
        self.enter()
        s.task.take_action_cnt += 1
        packet = s.publish("still before pending release")
        self.assertNotIn("keep_system0", packet["allowed_decisions"])
        self.assertEqual(
            packet["mixed_control"]["release_handback_options"], {"left": []}
        )

    def test_memory_repair_preserves_unresolved_opened_release_with_fresh_bindings(
        self,
    ):
        s = self.s
        self.enter()
        action = s.task.ownrobot.get_qpos()
        action[6] = 0.8
        s.task.ownrobot.state[:] = action
        s.task.take_action_cnt += 1
        s.native.last_obs = s.native.observation()
        with patch.object(HybridDirectSession, "_append_native_row"):
            s._append_native_row(dict(action=action))
        s.publish("opening observed, release unresolved")
        epoch, identity, count = (
            s.owner_epoch,
            s._mixed_grasp["instance_id"],
            s.task.take_action_cnt,
        )
        old_request = s.request_id
        reply = s.repair_semantics(
            request_id=s.request_id,
            reason="Correct completed memory only",
            evidence=evidence(s),
            next_text=s._operation_goal()[1],
            completed=["Prepare the verified workspace"],
            advance=False,
        )
        self.assertEqual(
            s._condition_summary()["approved_completed_subtasks"],
            ["Prepare the verified workspace"],
        )
        self.assertEqual(s._condition_summary()["committed_idx"], 1)
        self.assertEqual(s.task.take_action_cnt, count)
        self.assertEqual(s._mixed_grasp["goals"]["left"], "release")
        self.assertTrue(s._mixed_grasp["release_opening_observed"]["left"])
        self.assertEqual(s._mixed_grasp["owner_epoch"], epoch + 1)
        self.assertNotEqual(s._mixed_grasp["instance_id"], identity)
        self.assertNotEqual(s.request_id, old_request)
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "INTERACTION_MIX_REVIEW"
        )
        self.assertEqual(len(s.mixed_grasp_events), 1)
        s.model._latest_progress_condition.planner_committed_idx += 1
        self.assertIsNone(s._mixed_grasp_scope())

    def test_empty_secondary_hand_does_not_arm_a_release(self):
        s = self.s
        s._acquired_grasp_arms.clear()
        s.task.ownrobot.state[[6, 13]] = 1.0
        s.native.last_obs = s.native.observation()
        for a in s.model.pending_actions:
            a[[6, 13]] = 0.1
        s._next_event = s._operation_event()
        s.publish("both closing cues")
        s.run_approved_policy(mixed_response(s, "approve", 1))
        response = mixed_response(s, "keep_system0")
        response.update(evidence=evidence(s), acquired_arms=["left"])
        response["assessment"]["execution_evidence"] = (
            "Left target retained; right hand empty and not required here"
        )
        for action in s.model.pending_actions:
            action[[6, 13]] = 0.1
        s.publish("holding continuation, other hand unchanged")
        response.update(
            request_id=s.request_id,
            proposal_id=s.packet["system0_proposal"]["proposal_id"],
            evidence=evidence(s),
        )
        with patch.object(s, "run_until_event", return_value={"delegated": True}):
            s.run_mixed_keep(response)
        self.assertEqual(s._acquired_grasp_arms, {"left"})
        for a in s.model.pending_actions:
            a[[6, 13]] = [0.1, 0.9]
        self.assertIsNone(s._operation_event())
