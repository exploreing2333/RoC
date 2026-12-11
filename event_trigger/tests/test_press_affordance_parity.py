"""Recorded zero-motion input failures and unchanged independent-arm guards."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from event_trigger.engine.press_cycles import prefix_limit, withdrawal_prefix, validate
from event_trigger.engine.press_recovery import eligible, targets
from event_trigger.engine.episode_tools import tool_specs
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket

DATA = json.loads(
    (
        Path(__file__).parent / "fixtures/ranking_press_affordances.json"
    ).read_text()
)


class PressAffordanceParityTests(unittest.TestCase):
    def test_recorded_mixed_scope_does_not_offer_impossible_retreat(self):
        p = deepcopy(DATA["cases"]["530"]["packet"])
        ticket = DecisionTicket(p, tool_specs(hybrid_direct=True))
        self.assertNotIn("press_retreat", ticket.branches["eef"]["properties"])
        self.assertIn("target", ticket.branches["eef"]["properties"])
        self.assertIn("press_low_decision", ticket.branches["eef"]["properties"])
        self.assertFalse(eligible(p["owner"], p["mixed_control"]))
        p["mixed_control"]["goals"] = {"left": "press"}
        self.assertIn(
            "press_retreat",
            DecisionTicket(p, tool_specs(hybrid_direct=True)).branches["eef"][
                "properties"
            ],
        )

    def test_recorded_withdrawal_exposes_exact_ten_command_boundary(self):
        case = deepcopy(DATA["cases"]["532"])
        p, cycles = case["packet"], case["cycles"]
        before = deepcopy(case)
        bound = withdrawal_prefix(cycles, p)
        # The actor chose seven on retry; the unchanged guard actually permits
        # ten and rejects command eleven. Expose the real bound, not that choice.
        self.assertEqual(
            bound, dict(press_actions={"left": "unload"}, maximum_steps=10)
        )
        self.assertEqual(case, before)
        r = dict(
            mode="approve",
            press_actions=bound["press_actions"],
            steps=10,
            assessment=dict(execution_status="progressing", intent_status="aligned"),
        )
        validate(cycles, p, r)
        with self.assertRaisesRegex(ValueError, "renewed descent"):
            validate(cycles, p, dict(r, steps=11))
        p["press_review"]["withdrawal_prefix"] = bound
        ticket = DecisionTicket(p, tool_specs(hybrid_direct=True))
        self.assertIn(
            "withdrawal_prefix",
            ticket.branches["approve"]["properties"]["steps"]["description"],
        )
        # No global clamp: separately reviewed residual loading and corrections
        # retain their own trajectory and limits.
        self.assertEqual(
            ticket.branches["approve"]["properties"]["steps"]["maximum"], 32
        )
        self.assertEqual(ticket.branches["eef"]["properties"]["steps"]["maximum"], 5)

    def test_phase_bound_respects_horizon_direction_and_does_not_reuse_retired_receipt(
        self,
    ):
        case = deepcopy(DATA["cases"]["532"])
        p, cycles = case["packet"], case["cycles"]
        p["remaining_steps"] = 3
        self.assertEqual(withdrawal_prefix(cycles, p)["maximum_steps"], 3)
        p["remaining_steps"] = 32
        # Rotate own-robot coordinates and loading direction: no task/world-z recipe.
        for poses in [p["current_eef"], *p["system0_proposal"]["eef_trajectory"]]:
            for arm in ("left", "right"):
                q = poses[arm]["position"]
                poses[arm]["position"] = [q[2], q[1], q[0]]
        p["press_review"]["loading_directions"] = {"left": [-1.0, 0.0, 0.0]}
        self.assertEqual(withdrawal_prefix(cycles, p)["maximum_steps"], 10)
        p["press_review"]["confirmed_press"]["retreated"] = True
        self.assertIsNone(withdrawal_prefix(cycles, p))

    def test_unconfirmed_withdrawal_publishes_only_the_exact_motion_bound(self):
        case = deepcopy(DATA["cases"]["532"])
        p, cycles = case["packet"], case["cycles"]
        p["press_review"].pop("confirmed_press")
        bound = withdrawal_prefix(cycles, p)
        self.assertEqual(
            bound, dict(press_actions={"left": "unload"}, maximum_steps=10)
        )
        self.assertNotIn("confirmed_press", p["press_review"])
        p["press_review"]["low_point"] = {"at_ack": p["step_id"]}
        self.assertIsNone(withdrawal_prefix(cycles, p))

    def test_combined_retreat_host_keeps_the_same_scope_restrictions(self):
        for owner, goals, expected in [
            ("system0", {"left": "press"}, True),
            ("system0", {"left": "press", "right": "acquire"}, False),
            ("system0", {"left": "press", "right": "release"}, False),
            ("gpt", {"left": "press"}, False),
        ]:
            with self.subTest(owner=owner, goals=goals):
                scope = {"goals": goals}
                self.assertEqual(eligible(owner, scope), expected)
                s = SimpleNamespace(
                    owner=owner,
                    _mixed_grasp_scope=lambda: scope,
                    _press_arms=lambda: {"left"},
                )
                r = dict(
                    mode="eef",
                    steps=5,
                    press_actions={"left": "load"},
                    press_retreat=dict(load_steps=3, distance_m=0.02),
                    target={"left": {"position": [0.0, 0.0, 0.0]}},
                )
                if not expected:
                    with self.assertRaises(ValueError):
                        targets(s, r, [])


if __name__ == "__main__":
    unittest.main()
