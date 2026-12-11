"""Behavioral contracts for the composed mixed runtime using synthetic components."""

from copy import deepcopy
from math import cos, sin
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import numpy as np

if __package__:
    from .support import (
        ARMS,
        GOAL,
        SUCCESSOR,
        RoutingBoundary,
        assessment,
        composition,
        condition,
        evidence,
        mixed_response,
        session_double,
        tools_double,
    )
else:
    from support import (
        ARMS,
        GOAL,
        SUCCESSOR,
        RoutingBoundary,
        assessment,
        composition,
        condition,
        evidence,
        mixed_response,
        session_double,
        tools_double,
    )
from event_trigger.engine.combined_session import CombinedSession
from event_trigger.engine.direct_input import native_response
from event_trigger.engine.action_history import validate_original_eef_response
from event_trigger.engine.direct_step_limit import validate_steps
from event_trigger.engine.subtask_transactions import SubtaskCommitSession
from event_trigger.engine.successor_transactions import System05SuccessorDirectSession
from event_trigger.policy_agent.robodojo.robodojo_server.gpt_only_client import validate_action
from event_trigger.policy_agent.robodojo.robodojo_server.client import RoboDojoTools


def setUpModule():
    composition()


class ExecutionContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.session = session_double(self.temporary.name)

    def prepare(self):
        self.session._prepare_fresh_system0_proposal()
        self.session._next_event = self.session._operation_event()
        return self.session.publish("synthetic candidate review")

    def prediction(self):
        return self.session._assessment_prediction(assessment())

    def test_preview_requeues_first_action_and_executes_without_reingestion(self):
        session = self.session
        actuator = session.task.take_action
        session._prepare_fresh_system0_proposal()
        generated = session.model.generated_chunks[0]
        self.assertEqual(len(session.model.pending_actions), 32)
        for queued, expected in zip(session.model.pending_actions, generated):
            np.testing.assert_array_equal(queued, expected)
        self.assertEqual(session.task.actuator_calls, [])
        self.assertEqual(session.task.scene.physics_steps, 0)
        self.assertEqual(session.model.step_count, 0)
        self.assertEqual(len(session.model.observations), 1)
        self.assertEqual(len(session.model.progress_submissions), 1)
        self.assertEqual(session.task.take_action, actuator)
        CombinedSession._execute_system0_policy_step(session, session.task.get_obs())
        np.testing.assert_array_equal(session.task.actuator_calls[0], generated[0])
        self.assertEqual(
            (session.task.take_action_cnt, session.model.step_count), (1, 1)
        )
        self.assertEqual(len(session.model.pending_actions), 31)
        self.assertEqual(len(session.model.observations), 1)
        self.assertEqual(len(session.model.progress_submissions), 1)
        self.assertIsNone(session._system0_preview_prepared_for)

    def test_replan_reuses_ingested_observation_and_restores_all_temporary_hooks(self):
        session = self.session
        session._prepare_fresh_system0_proposal()
        session._discard_system0_suffix()
        hooks = {
            name: getattr(session.model, name)
            for name in (
                "_record_observation",
                "_collect_completed_progress",
                "_submit_progress",
                "_condition_for_replan",
            )
        }
        actuator = session.task.take_action
        revised = condition("Finish every part of the revised canonical goal")
        SubtaskCommitSession._replan_from_ingested_observation(session, revised)
        self.assertIs(session.model.generated_conditions[-1], revised)
        self.assertEqual(len(session.model.observations), 1)
        self.assertEqual(session.model.collect_calls, 1)
        self.assertEqual(len(session.model.progress_submissions), 1)
        self.assertEqual(
            (session.task.take_action_cnt, session.model.step_count), (0, 0)
        )
        self.assertEqual(len(session.model.pending_actions), 32)
        for name, hook in hooks.items():
            self.assertEqual(getattr(session.model, name), hook)
        self.assertEqual(session.task.take_action, actuator)
        session._discard_system0_suffix()
        session.model.fail_step = True
        with self.assertRaises(RuntimeError):
            SubtaskCommitSession._replan_from_ingested_observation(session, revised)
        for name, hook in hooks.items():
            self.assertEqual(getattr(session.model, name), hook)
        self.assertEqual(session.task.take_action, actuator)
        self.assertEqual(len(session.model.observations), 1)
        with self.assertRaises(RuntimeError):
            CombinedSession._prepare_fresh_system0_proposal(session)
        self.assertEqual(session.task.take_action, actuator)
        self.assertEqual(session.task.actuator_calls, [])

    def test_stale_request_or_changed_reviewed_suffix_cannot_authorize_actions(self):
        session = self.session
        self.prepare()
        tools = tools_double(session)
        response = mixed_response(session, "approve")
        response["request_id"] = "obsolete-request"
        for path in (
            str(tools.observation_path),
            str(tools.observation_path.with_name("obsolete.json")),
        ):
            with self.subTest(path=path), self.assertRaises(composition().InputError):
                tools.act(path, response)
        with self.assertRaises(composition().InputError):
            tools.act(
                str(tools.observation_path.with_name("obsolete.json")),
                mixed_response(session, "approve"),
            )
        options = dict(
            request_id=session.request_id,
            steps=1,
            proposal_id=session.packet["system0_proposal"]["proposal_id"],
            prediction=self.prediction(),
        )
        session._validate_action_approval(**options)
        original = session.model.pending_actions[-1].copy()
        session.model.pending_actions[-1][5] += 0.01
        with self.assertRaises(ValueError):
            session._validate_action_approval(**options)
        session.model.pending_actions[-1][:] = original
        for field in ("owner_epoch", "semantic_version", "_chunk_serial"):
            old = getattr(session, field)
            setattr(session, field, old + 1)
            with self.subTest(field=field), self.assertRaises(ValueError):
                session._validate_action_approval(**options)
            setattr(session, field, old)
        session._system0_preview_prepared_for = (1, 0)
        with self.assertRaises(RuntimeError):
            CombinedSession._execute_system0_policy_step(
                session, session.task.get_obs()
            )
        self.assertEqual(len(session.model.pending_actions), 32)
        self.assertEqual(session.task.actuator_calls, [])
        self.assertEqual(session.reviews, [])

    def prepare_progressing_takeover(self, *, contact):
        session = self.session
        self.prepare()
        session.run_approved_policy(mixed_response(session, "approve", 2))
        tools = tools_double(session)
        tools.observation_path = Path(evidence(session)["observation_paths"][0])
        self.session._mixed_grasp = None
        self.session.packet["allowed_decisions"].append("takeover")
        tools.request = deepcopy(session.packet)
        session.current_event = dict(
            type="PROGRESS_STAGNATION_REVIEW",
            layer="SUBTASK",
            evidence=dict(progress_gain=0.001),
        )
        response = mixed_response(session, "takeover")
        response["assessment"]["intent_status"] = "uncertain"
        response["assessment"]["intent_evidence"] = (
            "The approaching hand can push the mobile item off support before engagement"
        )
        response["evidence"] = evidence(session)
        return (tools, response)

    def test_plain_event_cannot_bypass_local_recovery_escalation_gate(self):
        (tools, response) = self.prepare_progressing_takeover(contact=False)
        response["assessment"]["intent_status"] = "misaligned"
        with self.assertRaisesRegex(ValueError, "Direct recovery requires"):
            tools.act(str(tools.observation_path), response)
        self.assertEqual(self.session.owner, "system0")
        self.assertEqual(self.session.task.take_action_cnt, 2)

    def test_selected_system0_prefix_discards_suffix_and_replans_with_zero_extra_actions(
        self,
    ):
        session = self.session
        self.prepare()
        old_chunk = session.model.generated_chunks[0]
        proposal = session.packet["system0_proposal"]["proposal_id"]
        reply = session.run_until_event(
            request_id=session.request_id,
            reason="Review after two real ACKs",
            steps=2,
            proposal_id=proposal,
            prediction=self.prediction(),
        )
        self.assertIsNone(reply["result"])
        self.assertEqual(
            (session.task.take_action_cnt, session.model.step_count), (2, 2)
        )
        for actual, expected in zip(session.task.actuator_calls, old_chunk[:2]):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(session.task.actuator_calls), 2)
        self.assertEqual(len(session.model.pending_actions), 32)
        self.assertEqual(session.model.inference_count, 2)
        self.assertEqual(len(session.model.observations), 3)
        receipt = session.system0_prefix_replans[-1]
        self.assertEqual(
            (
                receipt["executed_steps"],
                receipt["discarded_suffix"],
                receipt["native_actions_during_replan"],
            ),
            (2, 30, 0),
        )
        self.assertNotEqual(
            reply["packet"]["system0_proposal"]["proposal_id"], proposal
        )
        self.assertEqual(len(session._experience), 2)
        np.testing.assert_array_equal(
            session.model.pending_actions[0], session.model.generated_chunks[1][0]
        )

    def test_zero_edit_preserves_candidate_motion_and_continuous_grippers_then_invalidates_suffix(
        self,
    ):
        session = self.session
        self.prepare()
        request = session._mixed_request()
        response = mixed_response(session, "edit")
        original = type(
            "Candidate", (), {"fk": {"trajectory": request["policy_eef_trajectory"]}}
        )()
        targets = RoboDojoTools.correction_targets(original, response)
        for index, target in enumerate(targets):
            for arm in ARMS:
                expected = request["policy_eef_trajectory"][index][arm]
                np.testing.assert_allclose(
                    target[arm]["position"], expected["position"]
                )
                self.assertEqual(
                    target[arm]["gripper_opening"], expected["gripper_opening"]
                )
        self.assertNotEqual(
            targets[0]["left"]["position"], targets[1]["left"]["position"]
        )
        review = session._validate_action_approval(
            request_id=session.request_id,
            steps=2,
            proposal_id=response["proposal_id"],
            prediction=self.prediction(),
            decision="edit",
        )
        session._experience_before = session._system0_observation_snapshot()
        reply = session._execute_system0_edit(response, review, targets)
        self.assertEqual(len(session.task.actuator_calls), 2)
        self.assertEqual(len(session.model.pending_actions), 32)
        self.assertEqual(session.segments[-1]["discarded_system0_suffix"], 32)
        self.assertEqual(len(session._experience), 2)
        self.assertEqual([t["source"] for t in session._experience], ["GPT_ACTION"] * 2)
        self.assertEqual(len(session.model.observations), 3)
        self.assertNotEqual(
            reply["packet"]["system0_proposal"]["proposal_id"], response["proposal_id"]
        )
        for index, action in enumerate(session.task.actuator_calls):
            self.assertEqual(
                float(action[6]), targets[index]["left"]["gripper_opening"]
            )

    def test_public_mixed_edit_validates_assessment_and_executes_the_selected_candidate(
        self,
    ):
        session = self.session
        self.prepare()
        tools = tools_double(session)
        tools.request = deepcopy(session.packet)
        response = mixed_response(session, "edit", 1)
        reply = tools.act(str(tools.observation_path), response)
        self.assertIsNone(reply["result"])
        self.assertEqual(session.task.take_action_cnt, 1)
        self.assertEqual(len(session.model.pending_actions), 32)
        self.assertEqual(session._policy_history[-1]["response"], response)
        self.assertEqual(session._policy_history[-1]["executed_steps"], 1)
        self.assertEqual(session.owner, "system0")

    def test_direct_one_to_five_requires_explicit_booleans_and_remaining_horizon(self):
        session = self.session
        self.prepare()
        response = mixed_response(session, "eef", 1)
        for steps in range(1, 6):
            with self.subTest(steps=steps):
                validate_steps(steps, remaining=12)
                validate_action(
                    dict(response, steps=steps),
                    dict(session.packet, eef_execution_limit=5),
                )
        for invalid in (0, 6, -1, True, False, 1.0, np.int64(2), None):
            with self.subTest(steps=invalid), self.assertRaises(ValueError):
                validate_steps(invalid, remaining=12)
        for remaining in (0, 1, 3):
            with self.subTest(remaining=remaining), self.assertRaises(ValueError):
                validate_steps(remaining + 1, remaining=remaining)
        for arm in ARMS:
            for invalid in (None, 0, 1, "false", np.bool_(True)):
                bad = deepcopy(response)
                if invalid is None:
                    bad["target"][arm].pop("gripper_closed")
                else:
                    bad["target"][arm]["gripper_closed"] = invalid
                with (
                    self.subTest(arm=arm, value=invalid),
                    self.assertRaises(ValueError),
                ):
                    validate_original_eef_response(bad)
        response["target"]["left"]["gripper_closed"] = True
        original = deepcopy(response)
        converted = native_response(response)
        self.assertEqual(
            converted["gripper_commands"], {"left": "close", "right": "open"}
        )
        self.assertEqual(response, original)
        self.assertEqual(converted["steps"], response["steps"])
        self.assertEqual(session.task.actuator_calls, [])
        session._discard_system0_suffix()
        session.owner = "gpt"
        active = session._condition_summary()
        session.takeover = dict(
            takeover_id="direct-test",
            instance_id=active["instance_id"],
            text=GOAL,
            committed_idx=active["committed_idx"],
        )
        session.publish("direct action review")
        tools = tools_double(session)
        for steps in range(1, 6):
            tools.tick = session.task.take_action_cnt
            tools.observation_path = Path(evidence(session)["observation_paths"][0])
            direct = dict(
                mode="eef",
                request_id=session.request_id,
                steps=steps,
                reason="Hold the measured robot pose for the selected ACK count",
                target={
                    arm: dict(
                        position=list(pose["position"]),
                        quaternion_wxyz=list(pose["quaternion_wxyz"]),
                        gripper_closed=False,
                    )
                    for (arm, pose) in session._eef_summary().items()
                },
            )
            before = session.task.take_action_cnt
            for invalid in (0, 6, True):
                with (
                    self.subTest(steps=invalid),
                    self.assertRaises(composition().InputError),
                ):
                    tools.act(str(tools.observation_path), dict(direct, steps=invalid))
            missing_boolean = deepcopy(direct)
            missing_boolean["target"]["right"].pop("gripper_closed")
            with self.assertRaises(composition().InputError):
                tools.act(str(tools.observation_path), missing_boolean)
            self.assertEqual(session.task.take_action_cnt, before)
            tools.act(str(tools.observation_path), direct)
            self.assertEqual(session.task.take_action_cnt - before, steps)
            self.assertEqual(session._policy_history[-1]["executed_steps"], steps)
            self.assertEqual(session.owner, "gpt")
        self.assertEqual(session.task.take_action_cnt, 15)

    def test_eef_translation_and_rotation_bounds_are_per_arm_norms(self):
        session = self.session
        self.prepare()
        response = mixed_response(session, "eef", 1)
        for arm in ARMS:
            valid = deepcopy(response)
            origin = np.asarray(session.packet["current_eef"][arm]["position"])
            valid["target"][arm]["position"] = (origin + [0.03, 0.04, 0.0]).tolist()
            valid["target"][arm]["quaternion_wxyz"] = [
                cos(0.35 / 2),
                0.0,
                0.0,
                sin(0.35 / 2),
            ]
            validate_action(valid, session.packet)
            for delta, angle in (([0.04, 0.04, 0.0], 0.0), ([0.0, 0.0, 0.0], 0.35001)):
                invalid = deepcopy(response)
                invalid["target"][arm]["position"] = (origin + delta).tolist()
                invalid["target"][arm]["quaternion_wxyz"] = [
                    cos(angle / 2),
                    sin(angle / 2),
                    0.0,
                    0.0,
                ]
                with (
                    self.subTest(arm=arm, delta=delta, angle=angle),
                    self.assertRaises(ValueError),
                ):
                    validate_action(invalid, session.packet)
            candidate = type(
                "Candidate",
                (),
                {
                    "fk": {
                        "trajectory": session._mixed_request()["policy_eef_trajectory"]
                    }
                },
            )()
            edit = mixed_response(session, "edit", 1)
            edit["edit"][arm].update(
                delta_position=[0.03, 0.04, 0.0], delta_rotation_vector=[0.0, 0.0, 0.35]
            )
            target = RoboDojoTools.correction_targets(candidate, edit)[0][arm]
            expected = np.asarray(candidate.fk["trajectory"][0][arm]["position"]) + [
                0.03,
                0.04,
                0.0,
            ]
            np.testing.assert_allclose(target["position"], expected)
            for field, value in (
                ("delta_position", [0.04, 0.04, 0.0]),
                ("delta_rotation_vector", [0.0, 0.0, 0.35001]),
            ):
                invalid = deepcopy(edit)
                invalid["edit"][arm][field] = value
                with (
                    self.subTest(arm=arm, edit_field=field),
                    self.assertRaises(ValueError),
                ):
                    RoboDojoTools.correction_targets(candidate, invalid)
        self.assertEqual(session.task.actuator_calls, [])

    def test_whole_goal_memory_queries_real_system05_then_exact_successor_handoff(self):
        session = self.session
        self.prepare()
        session._discard_system0_suffix()
        session.owner = "gpt"
        active = session._condition_summary()
        session.takeover = dict(
            instance_id=active["instance_id"],
            text=GOAL,
            committed_idx=active["committed_idx"],
            takeover_id="synthetic-takeover",
        )
        session._initial_joint_return_status = {"verified": True}
        session.publish("whole goal locked")
        proof = evidence(
            session,
            instance_id=active["instance_id"],
            entire_subtask_complete=True,
            requirements=[
                dict(
                    description="Every clause of the full goal is satisfied",
                    satisfied=True,
                )
            ],
        )
        completed = active["approved_completed_subtasks"] + [GOAL]
        for invalid in (
            active["approved_completed_subtasks"],
            ["Only acquired the item"],
            [GOAL],
        ):
            with self.subTest(completed=invalid), self.assertRaises(ValueError):
                session.complete_subtask(
                    request_id=session.request_id,
                    reason="Complete the whole goal",
                    evidence=proof,
                    completed=invalid,
                )
        for fields in (
            dict(entire_subtask_complete=False),
            dict(instance_id="obsolete-goal"),
            dict(
                requirements=[
                    dict(
                        description="Only part of the goal is satisfied",
                        satisfied=False,
                    )
                ]
            ),
        ):
            with self.subTest(evidence=fields), self.assertRaises(ValueError):
                session.complete_subtask(
                    request_id=session.request_id,
                    reason="Complete the whole goal",
                    evidence=dict(proof, **fields),
                    completed=completed,
                )
        self.assertEqual(session.model.conditioner.successor_calls, [])
        session.model.conditioner.successor_text = "An unsuitable next operation"
        reply = session.complete_subtask(
            request_id=session.request_id,
            reason="Complete the whole goal",
            evidence=proof,
            completed=completed,
        )
        self.assertIsInstance(session, System05SuccessorDirectSession)
        self.assertEqual(session.owner, "gpt")
        self.assertEqual(session._condition_summary()["current_subtask"], GOAL)
        self.assertEqual(
            session.model.conditioner.successor_calls[0]["completed_subtasks"],
            completed,
        )
        self.assertEqual(
            session.model.conditioner.memory_calls[0]["completed_subtasks"],
            active["approved_completed_subtasks"],
        )
        self.assertEqual(
            reply["packet"]["allowed_decisions"],
            ["handoff", "retry_successor", "withdraw_completion"],
        )
        proposal_id = session.awaiting_successor["proposal"]["proposal_id"]
        session.model.conditioner.successor_text = SUCCESSOR
        session.retry_successor(
            request_id=session.request_id,
            reason="Review a fresh real System05 proposal",
            evidence=evidence(session),
        )
        old_proposal_id = proposal_id
        proposal_id = session.awaiting_successor["proposal"]["proposal_id"]
        self.assertNotEqual(proposal_id, old_proposal_id)
        self.assertEqual(len(session.model.conditioner.successor_calls), 2)
        self.assertEqual(
            session.model.conditioner.successor_calls[-1]["completed_subtasks"],
            completed,
        )
        self.assertEqual(session.model.conditioner.repair_calls, [])
        for candidate_id, text in (
            (old_proposal_id, None),
            (proposal_id, "GPT paraphrase"),
        ):
            with self.subTest(proposal_id=candidate_id), self.assertRaises(ValueError):
                session.handoff(
                    request_id=session.request_id,
                    reason="Approve successor",
                    evidence=evidence(session),
                    proposal_id=candidate_id,
                    next_text=text,
                )
        pending = session.awaiting_successor
        resume = Mock(return_value=dict(result=None, packet=session.packet))
        with patch.object(session, "run_until_event", resume):
            session.handoff(
                request_id=session.request_id,
                reason="Approve the actual System05 proposal",
                evidence=evidence(session),
                proposal_id=proposal_id,
                next_text=SUCCESSOR,
            )
        self.assertIsNone(session.awaiting_successor)
        self.assertEqual(session.owner, "system0")
        self.assertIsNone(session.takeover)
        self.assertEqual(session._condition_summary()["current_subtask"], SUCCESSOR)
        self.assertEqual(
            session._condition_summary()["approved_completed_subtasks"], completed
        )
        self.assertEqual(
            session.model.conditioner.repair_calls[-1]["approved_current_subtask"],
            pending["proposal"]["candidate_subtask"],
        )
        self.assertEqual(len(session.model.pending_actions), 32)
        self.assertEqual(len(session.model.observations), 1)
        self.assertEqual(session.task.actuator_calls, [])
        resume.assert_called_once()

    def test_stride_two_completion_on_odd_frame_syncs_history_before_successor(self):
        session = self.session
        session.model.progress_stride = 2
        self.prepare()
        CombinedSession._execute_system0_policy_step(session, session.task.get_obs())
        self.assertEqual(session.model.step_count, 1)
        calls_before = len(session.model.progress_submissions)
        events = []
        session.model.sync_progress_source_history = Mock(
            side_effect=lambda: events.append(
                ("history", session.model.step_count, len(session.model.observations))
            )
        )
        provider = session.model.conditioner
        original_memory = provider.sync_gpt_memory
        original_query = provider.propose_after_gpt_completion

        def memory(**patch):
            self.assertEqual(events[-1], ("history", 1, 2))
            events.append(("memory",))
            return original_memory(**patch)

        def query(**values):
            self.assertEqual(events[-1], ("memory",))
            events.append(("query",))
            return original_query(**values)

        provider.sync_gpt_memory, provider.propose_after_gpt_completion = memory, query
        session.owner = "gpt"
        active = session._condition_summary()
        session.takeover = dict(
            instance_id=active["instance_id"],
            text=GOAL,
            committed_idx=active["committed_idx"],
            takeover_id="odd-frame-takeover",
        )
        session._initial_joint_return_status = {"verified": True}
        session.publish("whole goal completed at an odd source frame")
        proof = evidence(
            session,
            instance_id=active["instance_id"],
            entire_subtask_complete=True,
            requirements=[
                dict(description="The whole stage is complete", satisfied=True)
            ],
        )
        session.complete_subtask(
            request_id=session.request_id,
            reason="Query from current RGB",
            evidence=proof,
            completed=active["approved_completed_subtasks"] + [GOAL],
        )
        self.assertEqual(events, [("history", 1, 2), ("memory",), ("query",)])
        self.assertEqual(len(session.model.progress_submissions), calls_before)
        self.assertEqual(
            (session.task.take_action_cnt, session.model.step_count), (1, 1)
        )
        proposal = session.awaiting_successor["proposal"]["proposal_id"]
        with patch.object(
            session,
            "run_until_event",
            return_value=dict(result=None, packet=session.packet),
        ):
            session.handoff(
                request_id=session.request_id,
                reason="Accept the actual successor",
                evidence=evidence(session),
                proposal_id=proposal,
            )
        self.assertEqual(events[-1], ("history", 1, 2))
        self.assertEqual(session.owner, "system0")
        self.assertEqual(len(session.model.pending_actions), 32)
        self.assertEqual(len(session.model.progress_submissions), calls_before)
        CombinedSession._execute_system0_policy_step(session, session.task.get_obs())
        session._ingest_before_external_action()
        self.assertEqual(
            (session.task.take_action_cnt, session.model.step_count), (2, 2)
        )
        self.assertEqual(len(session.model.progress_submissions), calls_before + 1)


if __name__ == "__main__":
    unittest.main()
