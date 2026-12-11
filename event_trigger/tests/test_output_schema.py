"""Every decision phase obeys the transport subset, including late handback."""

from copy import deepcopy
import unittest

from support import composition
from event_trigger.interaction_intent import press_actuation_schema
from event_trigger.policy_agent.robodojo.io import ControllerContractError, InputError
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    obj,
    validate_shape,
)
from event_trigger.policy_agent.robodojo.skill.output_schema import validate_output_schema


class OutputSchemaTests(unittest.TestCase):
    def test_all_control_modes_and_mixed_outcome_combinations(self):
        specs = composition().tool_specs(hybrid_direct=True)
        base = dict(
            owner="system0",
            step_id=12,
            remaining_steps=32,
            system05=dict(committed_idx=2),
            system0_proposal=dict(execution_limit=32),
            operation_review=dict(target="current_subtask"),
            failure_contract=dict(
                irreversible_conditions=[
                    dict(id="fixture_broken", criterion="Visible broken fixture")
                ]
            ),
            allowed_decisions=[
                "keep_system0",
                "approve",
                "edit",
                "eef",
                "takeover",
                "repair_semantics",
                "complete_subtask",
                "stop",
            ],
        )
        packets = [
            base,
            dict(base, step_id=0, initial_goal_review=True),
            dict(
                base,
                owner="gpt",
                allowed_decisions=[
                    "eef",
                    "return_initial_joints",
                    "complete_subtask",
                    "stop",
                ],
            ),
            dict(
                base,
                operation_review=dict(target="successor"),
                allowed_decisions=["handoff", "retry_successor", "correct_successor"],
            ),
        ]
        packets += [
            dict(
                base,
                owner="gpt",
                press_review=dict(states=states),
                allowed_decisions=["eef"],
            )
            for states in (
                {},
                {"left": "unloaded"},
                {"left": "unloaded", "right": "loading"},
            )
        ]
        for goals in (
            {"left": "acquire"},
            {"left": "release"},
            {"right": "press"},
            {"left": "press", "right": "release"},
            {"left": "press", "right": "press"},
        ):
            scope = dict(
                entry_step_id=1,
                goals=goals,
                release_handback_options={
                    a: ["released", "retained"]
                    for a, g in goals.items()
                    if g == "release"
                },
            )
            packet = dict(base, mixed_control=scope)
            packets += [
                packet,
                dict(
                    packet,
                    pending_transition={"proposal_id": "same-successor"},
                    allowed_decisions=[
                        *base["allowed_decisions"],
                        "accept_transition",
                        "verify_completion",
                    ],
                ),
            ]
        for packet in packets:
            with self.subTest(
                owner=packet["owner"],
                goals=packet.get("mixed_control"),
                modes=packet["allowed_decisions"],
            ):
                ticket = DecisionTicket(packet, specs)
                validate_output_schema(ticket.schema)
                for mode, branch in ticket.branches.items():
                    is_press = "press_review" in packet or any(
                        g == "press"
                        for g in packet.get("mixed_control", {})
                        .get("goals", {})
                        .values()
                    )
                    self.assertEqual(
                        "press_actions" in branch["properties"],
                        is_press and mode in ("approve", "edit", "eef"),
                    )

    def test_nonempty_receipts_accept_actual_arm_and_reject_invalid_citations(self):
        schema = press_actuation_schema(4, 9)
        for value in ({"left": 4}, {"right": 8}, {"left": 7, "right": 9}):
            validate_shape(value, schema)
        for value in (
            {},
            {"left": 3},
            {"right": 10},
            {"left": True},
            {"left": 5, "extra": 5},
        ):
            with self.subTest(value=value), self.assertRaises(InputError):
                validate_shape(value, schema)

    def test_invalid_host_schemas_fail_before_transport_without_silent_rewriting(self):
        valid = obj(dict(receipt=press_actuation_schema(1, 9)))
        cases = []
        for change in (
            {"minProperties": 1},
            {"required": []},
            {"additionalProperties": True},
        ):
            bad = deepcopy(valid)
            bad["properties"]["receipt"]["anyOf"][0].update(change)
            cases.append(bad)
        cases += [
            obj(dict(x=dict(type="integer", minimum=4, maximum=2))),
            obj(dict(x=dict(type="string", enum=[]))),
            obj(dict(x={"$ref": "#/$defs/missing"})),
            dict(anyOf=[valid]),
        ]
        for bad in cases:
            with self.subTest(schema=bad), self.assertRaises(ControllerContractError):
                validate_output_schema(bad)
