"""Completed strokes cannot escape into a fresh policy press; no extra polling."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import test_press_lowpoint as fixture
from support import mixed_response
from event_trigger.engine import press_continuation, press_lowpoint, press_routine
from event_trigger.engine.grasp_mix import GraspMixSession


class CompletionBoundaryTests(unittest.TestCase):
    setUp = fixture.PressLowPointTests.setUp
    response = fixture.PressLowPointTests.response
    execute = fixture.PressLowPointTests.execute

    def prepare_retreat(self, pending=False):
        s = self.s
        # The first reviewed command makes less than a full retreat; the next
        # candidate later contains another downstroke, just like recorded22.
        s.model.pending_actions[0][2] = 0.071
        # Re-publish the modified exact candidate before selecting it.
        s.publish("one residual command before complete retreat")
        r = self.response("visual_confirmed")
        r["steps"] = 1
        r["assessment"]["execution_status"] = "progressing"
        self.execute(r)
        self.assertFalse(press_lowpoint.confirmed(s)["retreated"])
        s.model.fixed_heights = lambda i, ack, q: (0.075 if i == 0 else 0.06, 0.1)
        s._discard_system0_suffix()
        s._prepare_fresh_system0_proposal()
        if pending:
            from test_press_conditional import proposal

            s.model.conditioner.pending_transition = proposal(s)
            s._announced_transition_ids.add("exact-next")
            del s._submission_event
        else:
            s._submission_event = lambda: None
        s.publish("finish confirmed retreat")
        return s

    def test_open_continuation_stops_at_retreat_before_next_descent(self):
        s = self.prepare_retreat()
        before = s.task.take_action_cnt
        self.assertTrue(press_continuation.offered(s.packet))
        r = mixed_response(s, "keep_system0")
        r.pop("steps", None)
        s.run_mixed_keep(r)
        self.assertEqual(s.task.take_action_cnt, before + 1)
        self.assertEqual(s.current_event["type"], "PRESS_RETREAT_COMPLETE_REVIEW")
        self.assertFalse(press_continuation.offered(s.packet))
        self.assertAlmostEqual(
            s._experience[-1]["after_eef"]["left"]["position"][2], 0.075
        )
        self.assertTrue(press_lowpoint.confirmed(s)["retreated"])

    def test_already_announced_successor_returns_without_rejudging_effect(self):
        s = self.prepare_retreat(True)
        before = s.task.take_action_cnt
        r = mixed_response(s, "keep_system0")
        r.pop("steps", None)
        s.run_mixed_keep(r)
        self.assertEqual(s.task.take_action_cnt, before + 1)
        self.assertEqual(s.packet["pending_transition"]["proposal_id"], "exact-next")
        self.assertIn("accept_transition", s.packet["allowed_decisions"])
        self.assertNotIn("low_point", s.packet["press_review"])
        self.assertEqual(s._condition_summary()["committed_idx"], 1)

    def test_independent_progress_still_preempts_retreat_continuation(self):
        s = self.prepare_retreat()
        before = s.task.take_action_cnt
        s._progress_event = lambda: dict(
            type="PROGRESS_DECLINE_REVIEW", layer="SUBTASK", blocking=True
        )
        r = mixed_response(s, "keep_system0")
        r.pop("steps", None)
        s.run_mixed_keep(r)
        self.assertEqual(s.task.take_action_cnt, before)
        self.assertIn("PROGRESS_DECLINE_REVIEW", str(s.current_event))


class RecordedArmBindingTests(unittest.TestCase):
    def replay(self, case, task="episode_alpha", acquired=(), declared=True):
        goal = (1, "Current press occurrence")
        s = SimpleNamespace(
            task_name=task,
            owner="system0",
            press_routine_config=dict(enabled=True),
            task=SimpleNamespace(take_action_cnt=case["start"]),
            _experience=[],
            _press_profile=dict(
                goal=goal,
                arms=(case["declared"],) if declared else (),
                entry_step_id=case["start"],
            ),
            _operation_goal=lambda: goal,
            _mixed_grasp_scope=lambda: None,
            _acquired_grasp_arms=set(acquired),
        )
        s._press_arms = lambda: GraspMixSession._press_arms(s)
        s._press_cycles = lambda: GraspMixSession._press_cycles(s)
        events = []
        s._record_mixed_grasp = lambda *a, **k: events.append((a, k))
        for row in deepcopy(case["records"]):
            s.task.take_action_cnt = row["after_step_id"]
            s._experience.append(row)
            press_routine.record_ack(s, row)
        return s, events

    def test_real_moving_arm_remains_a_candidate_without_replacing_intent(self):
        data = json.loads(
            (
                Path(__file__).parent / "fixtures/press_arm_bindings.json"
            ).read_text()
        )
        for case in data["cases"]:
            with self.subTest(seed=case["seed"], start=case["start"]):
                s, events = self.replay(case)
                self.assertEqual(s._press_profile["arms"], (case["declared"],))
                self.assertEqual(s._press_arms(), {case["declared"]})
                self.assertIn(case["actual"], s._press_profile["motion_candidate_arms"])
                if case["actual"] != case["declared"]:
                    self.assertNotIn(case["actual"], s._press_cycles())
                self.assertTrue(events)
                self.assertNotIn("low_confirmation", s._press_profile)
                self.assertFalse(s._press_profile.get("outcome_verified", False))

    def test_undeclared_operation_and_held_object_are_not_reclassified(self):
        case = json.loads(
            (
                Path(__file__).parent / "fixtures/press_arm_bindings.json"
            ).read_text()
        )["cases"][0]
        s, events = self.replay(case, task="transport", declared=False)
        self.assertEqual(events, [])
        s, events = self.replay(case, task="transport")
        self.assertTrue(events)
        s, events = self.replay(case, acquired=[case["actual"]])
        self.assertEqual(events, [])


def test_recorded22_returns_at_actual_retreat_instead_of_the_later_progress_event():
    case = json.loads(
        (
            Path(__file__).parent / "fixtures/press_confirmed_retreat.json"
        ).read_text()
    )
    goal = (1, "Press current button once")
    s = SimpleNamespace(
        owner="system0",
        owner_epoch=1,
        semantic_version=1,
        _operation_goal=lambda: goal,
        _condition_summary=lambda: dict(instance_id="current"),
        _pending_transition=lambda: dict(proposal_id="announced"),
        _announced_transition_ids={"announced"},
        _press_profile=dict(goal=goal),
        _experience=[],
    )
    s._press_continuation = press_continuation._identity(s)
    effect = case["records"][0]
    s._press_profile["low_confirmation"] = dict(
        identity=press_lowpoint.identity(s),
        basis="visual_displacement",
        effect_ack=case["effect_ack"],
        arms=["left"],
        low_z={"left": effect["after_eef"]["left"]["position"][2]},
        native_success_inferred=False,
    )
    found = None
    for row in case["records"]:
        s._experience.append(row)
        if row["after_step_id"] <= case["continue_ack"]:
            continue
        event = press_continuation.completion_event(s)
        if event:
            found = row["after_step_id"]
            break
    assert found == case["expected_retreat_ack"]
    assert event["evidence"]["reuse_confirmed_effect"]
    assert "announced" not in s._announced_transition_ids
