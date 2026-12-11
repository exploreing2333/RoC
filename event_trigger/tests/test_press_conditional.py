"""Behavioral checks through the composed engine and current decision ticket."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import test_press_lowpoint as fixture
from support import composed_tools_double, composition, mixed_response
from event_trigger.engine import press_lowpoint as low, press_transaction as transaction
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket


def proposal(s, text=None):
    a = s._condition_summary()
    return dict(
        schema="monitor.transition_candidate.v1",
        proposal_id="exact-next",
        from_committed_idx=a["committed_idx"],
        to_committed_idx=a["committed_idx"] + 1,
        from_subtask=a["current_subtask"],
        candidate_subtask=text or a["current_subtask"],
        same_text_event_allowed=True,
        memory_update=a["current_subtask"],
        memory_version=s.memory_version,
        completed_input=a["approved_completed_subtasks"] + [a["current_subtask"]],
    )


class ConditionalPressTests(unittest.TestCase):
    setUp = fixture.PressLowPointTests.setUp
    response = fixture.PressLowPointTests.response
    execute = fixture.PressLowPointTests.execute

    def setup_joint(self, decision="visual_confirmed", steps=3):
        s = self.s
        s.model.conditioner.pending_transition = proposal(s)
        # The proposal is already visible, not an unreviewed new event mid-prefix.
        del s._submission_event
        s._announced_transition_ids.add("exact-next")
        s.publish("Low point with the exact available successor")
        r = self.response(decision)
        r["steps"] = steps
        if decision == "visual_confirmed":
            r["assessment"]["execution_status"] = "progressing"
        r["after_press_successor"] = dict(
            proposal_id="exact-next",
            reason="The next single occurrence follows this confirmed press and retreat.",
            other_requirements_satisfied=True,
            press_arms=["right"],
        )
        r["evidence"] = dict(
            reason=r["reason"],
            instance_id=s._condition_summary()["instance_id"],
            observation_paths=[
                str(
                    s.output
                    / "observations"
                    / f"{s.observation_index - 1:04d}"
                    / "observation.json"
                )
            ],
        )
        return r

    def pause_new_stage(self):
        run = self.s._run_system0_interval

        def operation(**kw):
            if kw["prior"]["type"] == "CONDITIONAL_PRESS_COMMIT":
                self.s._next_event = dict(
                    type="TEST_NEXT_STAGE", layer="SUBTASK", blocking=True
                )
                return dict(
                    result=None, packet=self.s.publish("next-stage test boundary")
                )
            return run(**kw)

        self.s._run_system0_interval = operation

    def test_joint_review_commits_once_after_exact_motion_and_preserves_repeated_label(
        self,
    ):
        s = self.s
        r = self.setup_joint()
        self.pause_new_stage()
        before = deepcopy(s._condition_summary())
        count = len(s.reviews)
        self.execute(r)
        record = s._press_after_motion_transactions[-1]
        self.assertEqual(record["status"], "committed", record)
        self.assertEqual(s.task.take_action_cnt, 6)
        self.assertEqual(len(s.reviews), count + 1)
        self.assertEqual(
            s._condition_summary()["committed_idx"], before["committed_idx"] + 1
        )
        self.assertEqual(
            s._condition_summary()["approved_completed_subtasks"],
            before["approved_completed_subtasks"] + [before["current_subtask"]],
        )
        self.assertIsNone(low.confirmed(s))
        self.assertEqual(s._press_profile["arms"], ("right",))
        self.assertEqual(
            len(json.loads((s.output / "stage_commits.json").read_text())), 1
        )
        with self.assertRaises(ValueError):
            self.execute(r)

    def test_ticket_and_tool_admit_joint_shorthand_and_archive_explicit_targets(self):
        s = self.s
        r = self.setup_joint("deepen", 5)
        self.pause_new_stage()
        r["target"] = {"down_m": 0.012}
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        decision = {
            k: v for k, v in r.items() if k in ticket.branches["eef"]["properties"]
        }
        bound = ticket.bind(decision, tools.request)
        tools.act(str(tools.observation_path), bound)
        self.assertEqual(s._press_after_motion_transactions[-1]["status"], "committed")
        self.assertAlmostEqual(
            s.segments[-1]["response"]["target"]["left"]["position"][2], 0.058
        )
        self.assertEqual(
            json.loads((s.output / "stage_commits.json").read_text())[-1]["evidence"][
                "press_confirmation"
            ]["basis"],
            "reviewed_loading_execution",
        )

    def test_committed_same_label_same_hand_binds_the_native_condition_instance(self):
        s = self.s
        r = self.setup_joint("deepen", 5)
        self.pause_new_stage()
        r["after_press_successor"]["press_arms"] = ["left"]
        self.execute(r)
        self.assertEqual(s._press_after_motion_transactions[-1]["status"], "committed")
        self.assertEqual(
            s._press_profile["repeat_press_binding"],
            (
                s._condition_summary()["instance_id"],
                s.owner_epoch,
                s.semantic_version,
                s.memory_version,
            ),
        )

    def test_no_conditional_choice_preserves_explicit_short_endpoint(self):
        r = self.setup_joint()
        r.pop("after_press_successor")
        r["steps"] = 1
        before = self.s._operation_goal()
        self.execute(r)
        self.assertEqual(self.s.task.take_action_cnt, 4)
        self.assertEqual(self.s._operation_goal(), before)
        self.assertFalse(getattr(self.s, "_press_after_motion_transactions", []))

    def test_successor_direction_commits_after_old_frame_motion_without_extra_review(
        self,
    ):
        s = self.s
        r = self.setup_joint("deepen", 5)
        self.pause_new_stage()
        r["after_press_successor"]["loading_directions"] = {"right": [1.0, 0.0, 0.0]}
        count = len(s.reviews)
        stage = s._condition_summary()["committed_idx"]
        tools = composed_tools_double(s)
        ticket = DecisionTicket(
            tools.request, composition().tool_specs(hybrid_direct=True)
        )
        decision = {
            k: v for k, v in r.items() if k in ticket.branches["eef"]["properties"]
        }
        bound = ticket.bind(decision, tools.request)
        tools.act(str(tools.observation_path), bound)
        self.assertEqual(s._press_after_motion_transactions[-1]["status"], "committed")
        self.assertEqual(s.task.take_action_cnt, 8)
        self.assertEqual(len(s.reviews), count + 1)
        self.assertEqual(s._condition_summary()["committed_idx"], stage + 1)
        self.assertEqual(
            s._press_profile["loading_directions"], {"right": [1.0, 0.0, 0.0]}
        )
        self.assertIsNone(low.confirmed(s))
        self.assertAlmostEqual(
            s.segments[-1]["response"]["target"]["left"]["position"][2], 0.058
        )

    def test_missing_retreat_does_not_commit(self):
        s = self.s
        r = self.setup_joint("deepen", 3)
        r.pop("press_retreat")
        self.execute(r)
        self.assertEqual(
            s._press_after_motion_transactions[-1]["invalidation"],
            "effect_or_actual_retreat_missing",
        )
        self.assertEqual(s._condition_summary()["committed_idx"], 1)

    def test_changed_proposal_owner_memory_and_progress_invalidate(self):
        for mutation in ("proposal", "memory", "owner", "progress"):
            with self.subTest(mutation=mutation):
                self.setUp()
                s = self.s
                r = self.setup_joint()
                prepare = transaction.prepare(s, r)
                # Execute the real exact selected prefix, then exercise the prepared
                # transaction at the same commit boundary with one changed input.
                ordinary = deepcopy(r)
                ordinary.pop("after_press_successor")
                out = self.execute(ordinary)
                if mutation == "proposal":
                    s.model.conditioner.pending_transition["proposal_id"] = "different"
                elif mutation == "memory":
                    s.memory_version += 1
                elif mutation == "owner":
                    s.owner_epoch += 1
                else:
                    s.current_event = dict(
                        type="PROGRESS_DECLINE_REVIEW", layer="SUBTASK", blocking=True
                    )
                transaction.finish(s, r, prepare, out)
                self.assertEqual(prepare["status"], "not_committed")
                self.assertEqual(s._condition_summary()["committed_idx"], 1)

    def test_unknown_and_terminal_successors_cannot_be_preauthorized(self):
        s = self.s
        r = self.setup_joint()
        for change in ("terminal", "different", "preparation"):
            with self.subTest(change=change):
                p = deepcopy(s.model.conditioner.pending_transition)
                q = deepcopy(r)
                if change == "terminal":
                    s.model.conditioner.pending_transition["candidate_subtask"] = (
                        "task completed"
                    )
                elif change == "different":
                    q["after_press_successor"]["proposal_id"] = "not-visible"
                else:
                    q["press_low_decision"] = "preparation"
                with self.assertRaises(ValueError):
                    self.execute(q)
                self.assertEqual(s.task.take_action_cnt, 3)
                s.model.conditioner.pending_transition = p

    def test_proposal_changed_during_history_drain_returns_a_fresh_view_without_motion(
        self,
    ):
        s = self.s
        r = self.setup_joint()
        record = transaction.prepare(s, r)
        ordinary = deepcopy(r)
        ordinary.pop("after_press_successor")
        out = self.execute(ordinary)
        before = s.task.take_action_cnt
        old_request = s.request_id
        collect = s.model._collect_completed_progress

        def change():
            collect()
            s.model.conditioner.pending_transition["proposal_id"] = (
                "arrived-during-drain"
            )

        s.model._collect_completed_progress = change
        reply = transaction.finish(s, r, record, out)
        self.assertEqual(record["status"], "not_committed")
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertNotEqual(reply["packet"]["request_id"], old_request)
        self.assertEqual(
            reply["packet"]["pending_transition"]["proposal_id"], "arrived-during-drain"
        )
        self.assertEqual(s._condition_summary()["committed_idx"], 1)

    def test_provider_commit_failure_restores_local_scope_and_never_replays_motion(
        self,
    ):
        s = self.s
        r = self.setup_joint()
        before = deepcopy(s._condition_summary())

        def fail(**kwargs):
            raise RuntimeError("Injected provider transaction failure")

        s.model.conditioner.repair_semantic_state = fail
        with self.assertRaisesRegex(RuntimeError, "Injected provider"):
            self.execute(r)
        self.assertEqual(s.task.take_action_cnt, 6)
        self.assertEqual(s._condition_summary(), before)
        self.assertEqual(s.memory_version, 0)
        self.assertIsNotNone(s._mixed_grasp_scope())
        self.assertEqual(
            s._press_after_motion_transactions[-1]["status"], "not_committed"
        )
        with self.assertRaises(ValueError):
            self.execute(r)
        self.assertEqual(s.task.take_action_cnt, 6)

    def test_partial_loading_or_tracking_failure_does_not_commit(self):
        s = self.s
        r = self.setup_joint("deepen", 5)
        execute = s.native.controller.execute

        def short(task, action):
            action = action.copy()
            action[2] += 0.006
            return execute(task, action)

        s.native.controller.execute = short
        self.execute(r)
        self.assertEqual(
            s._press_after_motion_transactions[-1]["status"], "not_committed"
        )
        self.assertEqual(s.task.take_action_cnt, 6)
        self.assertIsNone(low.confirmed(s))

    def test_original_loading_tolerance_survives_same_endpoint_retry(self):
        s = self.s
        r = self.response()
        execute = s.native.controller.execute

        def short(task, action):
            action = action.copy()
            action[2] += 0.003
            return execute(task, action)

        s.native.controller.execute = short
        self.execute(r)
        plan = deepcopy(low.window(s)["loading_plan"])
        self.assertEqual(plan["arms"]["left"]["tolerance_m"], 0.002)
        s.native.controller.execute = execute
        q = self.response()
        q["target"] = {"continue_loading": plan["plan_id"]}
        self.execute(q)
        self.assertEqual(low.window(s)["loading_plan"], plan)
        self.assertIsNotNone(low.confirmed(s))

    def test_endpoint_requirement_keeps_tracking_separate(self):
        from event_trigger.policy_agent.robot_control.control import GuardedController
        from types import SimpleNamespace

        controller = object.__new__(GuardedController)
        controller.robot = SimpleNamespace(
            get_left_ee_pose=lambda: [0, 0, 0.003, 1, 0, 0, 0]
        )
        controller._loading_endpoint = {
            "left": dict(position=[0, 0, 0], tolerance_m=0.002)
        }
        self.assertFalse(controller.loading_endpoint_reached())
        controller.robot.get_left_ee_pose = lambda: [0, 0, 0.0015, 1, 0, 0, 0]
        self.assertTrue(controller.loading_endpoint_reached())


class DeferredProposalTests(unittest.TestCase):
    def test_early_same_label_is_deferred_but_low_and_progress_are_live(self):
        import test_press_routine as routine

        routine.PressRoutineTests.setUp(self)
        s = self.s
        del s._submission_event
        s.model.conditioner.pending_transition = proposal(s)
        out = s.run_mixed_keep(mixed_response(s, "keep_system0"))
        self.assertEqual(s.task.take_action_cnt, 3)
        self.assertEqual(s._condition_summary()["committed_idx"], 1)
        self.assertIn("PRESS_LOW_POINT_REVIEW", str(out["packet"]["supervisor_event"]))
        self.assertIn(
            "SUBTASK_SUBMISSION_REVIEW", str(out["packet"]["supervisor_event"])
        )
        self.assertEqual(len(s.reviews), 1)

    def test_other_target_and_progress_are_not_deferred(self):
        import test_press_routine as routine

        for kind in ("different", "progress"):
            with self.subTest(kind=kind):
                routine.PressRoutineTests.setUp(self)
                s = self.s
                del s._submission_event
                s.model.conditioner.pending_transition = proposal(
                    s, "Another button" if kind == "different" else None
                )
                if kind == "progress":
                    s._progress_event = lambda: dict(
                        type="PROGRESS_STAGNATION_REVIEW",
                        layer="SUBTASK",
                        blocking=True,
                    )
                s.run_mixed_keep(mixed_response(s, "keep_system0"))
                self.assertEqual(s.task.take_action_cnt, 0)
                self.assertEqual(s._condition_summary()["committed_idx"], 1)


if __name__ == "__main__":
    unittest.main()


class LoadingControllerTests(unittest.TestCase):
    def controller(self, converge_at=None):
        import numpy as np
        from types import SimpleNamespace
        from event_trigger.policy_agent.robot_control.control import GuardedController

        c = object.__new__(GuardedController)
        state = np.zeros(14)
        c.entity = SimpleNamespace(
            get_qpos=lambda: state.copy(),
            get_qlimits=lambda: np.tile([-3.0, 3.0], (14, 1)),
        )
        c.ids = {"left": np.arange(6), "right": np.arange(7, 13)}
        scene = SimpleNamespace(ticks=0, get_timestep=lambda: 0.01)
        scene.step = lambda: setattr(scene, "ticks", scene.ticks + 1)
        robot = SimpleNamespace(
            get_left_gripper_val=lambda: 1.0,
            get_right_gripper_val=lambda: 1.0,
            set_arm_joints=lambda *a: None,
            set_gripper=lambda *a: None,
            _entity_qf=lambda *a: None,
            get_left_ee_pose=lambda: [
                0,
                0,
                0.001 if converge_at and scene.ticks >= converge_at else 0.003,
                1,
                0,
                0,
                0,
            ],
        )
        c.robot = robot
        c.trajectory_free = lambda a: True
        c.tracking = lambda a: {arm: dict(passed=True) for arm in c.ids}
        task = SimpleNamespace(
            eval_success=False,
            take_action_cnt=0,
            step_lim=10,
            scene=scene,
            _update_render=lambda: None,
            check_success=lambda: False,
        )
        return c, task, np.zeros(14)

    def test_strict_endpoint_uses_existing_bounded_settle_without_extra_ack(self):
        c, t, a = self.controller(35)
        c._loading_endpoint = {"left": dict(position=[0, 0, 0], tolerance_m=0.002)}
        result = c.execute(t, a)
        self.assertEqual(t.take_action_cnt, 1)
        self.assertEqual(t.scene.ticks, 35)
        self.assertTrue(result["tracking_ok"])
        self.assertTrue(result["loading_endpoint_reached"])
        c, t, a = self.controller()
        c.execute(t, a)
        self.assertEqual(t.scene.ticks, 30)
        self.assertEqual(t.take_action_cnt, 1)

    def test_unreachable_endpoint_reports_shortfall_with_finite_physics_and_no_replay(
        self,
    ):
        c, t, a = self.controller()
        c._loading_endpoint = {"left": dict(position=[0, 0, 0], tolerance_m=0.002)}
        result = c.execute(t, a)
        self.assertEqual(t.scene.ticks, 45)
        self.assertEqual(t.take_action_cnt, 1)
        self.assertTrue(result["tracking_ok"])
        self.assertFalse(result["loading_endpoint_reached"])


class RecordedLoadingTests(unittest.TestCase):
    def test_actual_65_69_73_feedback_keeps_original_tolerance_and_exposes_no_progress(
        self,
    ):
        from types import SimpleNamespace

        data = json.loads(
            (
                Path(__file__).parent / "fixtures/press_loading.json"
            ).read_text()
        )
        current = dict(items=[dict(arm="left")], at_ack=65)
        s = SimpleNamespace(
            _eef_summary=lambda: data["initial"],
            task=SimpleNamespace(take_action_cnt=65),
            _experience=[],
        )
        first = dict(
            request_id="ack65",
            target=data["attempts"][0]["target"],
            press_low_decision="deepen",
        )
        low.bind_loading_plan(s, current, first)
        original = deepcopy(current["loading_plan"])
        for row in data["attempts"]:
            s._eef_summary = lambda row=row: row["measured"]
            s.task.take_action_cnt = row["ack"]
            s._experience = [dict(after_step_id=row["ack"])]
            with patch.object(low, "window", return_value=current):
                self.assertFalse(
                    low.loading_result(s, dict(first, target=row["target"]))
                )
            # A new same-endpoint request retains the initial 2mm requirement,
            # rather than shrinking it to ~0.6mm from the residual 3mm error.
            low.bind_loading_plan(
                s, current, dict(first, target=row["target"], request_id="retry")
            )
            self.assertEqual(current["loading_plan"], original)
            self.assertTrue(row["tracking_ok"])
        self.assertTrue(
            current["loading_feedback"]["no_progress_since_previous_attempt"]
        )
        self.assertEqual(current["status"], "loading_failed")
