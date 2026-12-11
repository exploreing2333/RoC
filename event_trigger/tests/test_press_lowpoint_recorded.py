"""Read-only contract replay of the seed100014 failures; no model or simulator."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from event_trigger.engine import press_lowpoint as low
from event_trigger.engine.press_cycles import validate
from event_trigger.engine.episode_tools import tool_specs
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket

DATA = json.loads(
    (Path(__file__).parent / "fixtures/press_lowpoint.json").read_text()
)


def session(ack):
    packet = deepcopy(DATA["cases"][str(ack)]["packet"])
    condition = packet["system05"]
    goal = (condition["committed_idx"], condition["current_subtask"])
    point = packet["press_review"]["low_point"]
    item = point["occurrences"][0]
    cycles = {
        "left": dict(
            start=item["start_ack"], low=item["low_ack"], low_z=item["low_z"], end=None
        )
    }
    s = SimpleNamespace(
        packet=packet,
        task_name="episode_alpha",
        owner="system0",
        owner_epoch=packet["semantic_version"],
        request_id=packet["request_id"],
        task=SimpleNamespace(take_action_cnt=ack),
        press_routine_config=dict(enabled=True),
        _press_profile=dict(goal=goal, arms=("left",), cycles=cycles),
        _mixed_grasp=deepcopy(packet["mixed_control"]),
        _experience=[deepcopy(r) for r in DATA["records"] if r["after_step_id"] <= ack],
        _condition_summary=lambda: condition,
        _operation_goal=lambda: goal,
    )
    s._press_cycles = lambda: s._press_profile["cycles"]
    s._mixed_grasp_scope = lambda: s._mixed_grasp
    s._press_arms = lambda: set(s._press_profile["arms"])
    s._eef_summary = lambda: s.packet["current_eef"]
    s._grippers = lambda: [
        s.packet["current_eef"][a]["gripper_opening_command"] for a in ("left", "right")
    ]
    s._press_profile["low_review"] = dict(
        identity=low.identity(s),
        request_id=s.request_id,
        at_ack=point["at_ack"],
        items=deepcopy(point["occurrences"]),
        status="awaiting_decision",
    )
    return s


class RecordedLowPointTests(unittest.TestCase):
    def test_ack161_remaining_loading_and_retreat_share_one_confirmed_prefix(self):
        s = session(161)
        r = deepcopy(DATA["cases"]["161"]["decision"])
        # Previously: unload was rejected for residual loading, load was
        # rejected because confirmation forced unload. The real candidate also
        # contains a later reversal, whose exact boundary remains protected.
        limit = low.visual_prefix_limit(s, s.packet)
        self.assertGreater(limit, 2)
        self.assertLess(limit, r["steps"])
        for phase in ("load", "unload"):
            r.update(
                press_low_decision="visual_confirmed",
                steps=limit,
                press_actions={"left": phase},
            )
            low.validate(s, r)
            validate(s._press_cycles(), s.packet, r)
            with self.assertRaises(ValueError):
                validate(s._press_cycles(), s.packet, dict(r, steps=limit + 1))

    def test_ack268_and414_edit_bind_the_already_declared_visible_effect(self):
        for ack in (268, 414):
            with self.subTest(ack=ack):
                s = session(ack)
                r = deepcopy(DATA["cases"][str(ack)]["decision"])
                ticket = DecisionTicket(s.packet, tool_specs(hybrid_direct=True))
                self.assertIn("press_low_decision", ticket.branches["edit"]["required"])
                # This is the only new actor field. Retain the recorded edit,
                # selected steps and full public assessment without new motion.
                r["press_low_decision"] = "visual_confirmed"
                validate(s._press_cycles(), s.packet, r)
                low.bind(s, r)
                self.assertEqual(low.confirmed(s)["effect_ack"], ack)
                self.assertEqual(low.window(s)["status"], "confirmed")
                self.assertAlmostEqual(
                    low.confirmed(s)["low_z"]["left"],
                    s.packet["current_eef"]["left"]["position"][2],
                )
                self.assertTrue(
                    low.may_resume(
                        s,
                        r,
                        dict(
                            executed_steps=r["steps"],
                            controller_status={"tracking_ok": True},
                        ),
                    )
                )

    def test_ack273_actual_retreat_cannot_keep_the_ack268_loaded_only_schema(self):
        s = session(268)
        s.packet = deepcopy(DATA["cases"]["273"]["packet"])
        s.request_id = s.packet["request_id"]
        s._experience = [
            deepcopy(r) for r in DATA["records"] if r["after_step_id"] <= 273
        ]
        s.packet["allowed_decisions"] += ["complete_subtask", "accept_transition"]
        with patch.object(low, "candidates", return_value=[]):
            low.attach(s, s.packet)
        self.assertNotIn("low_point", s.packet["press_review"])
        self.assertIn("accept_transition", s.packet["allowed_decisions"])
        self.assertIsNone(low.confirmed(s))
        self.assertEqual(low.window(s)["status"], "retreated_unresolved")

    def test_delayed_confirmation_keeps_effect268_not_retreat278_height(self):
        s = session(268)
        current = low.window(s)
        s.packet = deepcopy(DATA["cases"]["278"]["packet"])
        s._experience = [
            deepcopy(r) for r in DATA["records"] if r["after_step_id"] <= 278
        ]
        low._confirm(s, current, "visual_displacement", 268)
        receipt = low.confirmed(s)
        self.assertAlmostEqual(receipt["low_z"]["left"], 0.9313018321990967)
        self.assertTrue(receipt["retreated"])
        self.assertNotEqual(
            receipt["low_z"]["left"], s.packet["current_eef"]["left"]["position"][2]
        )

    def test_ack219_existing_successful_loading_confirmation_is_preserved(self):
        s = session(219)
        r = deepcopy(DATA["cases"]["219"]["decision"])
        low.bind(s, r)
        ack = 219 + r["press_retreat"]["load_steps"]
        actual = next(row for row in DATA["records"] if row["after_step_id"] == ack)
        s.task.take_action_cnt = ack
        s.packet["current_eef"] = deepcopy(actual["after_eef"])
        s._experience = [
            deepcopy(row) for row in DATA["records"] if row["after_step_id"] <= ack
        ]
        self.assertTrue(low.loading_result(s, r))
        self.assertEqual(low.confirmed(s)["basis"], "reviewed_loading_execution")
        self.assertEqual(low.confirmed(s)["effect_ack"], ack)


if __name__ == "__main__":
    unittest.main()
