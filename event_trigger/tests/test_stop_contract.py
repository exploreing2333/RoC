"""Incomplete evidence is not authorization to abandon the scene."""

from copy import deepcopy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from support import (
    composition,
    session_double,
    tools_double,
    composed_tools_double,
    evidence,
)
from event_trigger.failure_contract import filter_decisions, validate_stop
from event_trigger.policy_agent.robodojo.skill.decision_contract import (
    DecisionTicket,
    validate_shape,
)
from event_trigger.policy_agent.robodojo.io import ControllerContractError, InputError


class StopContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = session_double(self.tmp.name)
        self.s._prepare_fresh_system0_proposal()
        self.s.publish("review")

    def test_uncertainty_stop_is_rejected_by_schema_and_host_without_mutation(self):
        s = self.s
        ticket = DecisionTicket(s.packet, composition().tool_specs())
        for condition in (None, "other", "uncertain"):
            response = dict(
                mode="stop",
                request_id=s.request_id,
                reason="The interaction outcome remains unresolved",
                evidence=evidence(s),
            )
            if condition is not None:
                response["evidence"]["stop_condition"] = condition
            before = (s.task.take_action_cnt, deepcopy(s.reviews), deepcopy(s.history))
            tools = tools_double(s)
            with self.assertRaises(composition().InputError):
                tools.act(str(tools.observation_path), response)
            self.assertEqual(before, (s.task.take_action_cnt, s.reviews, s.history))
        with self.assertRaises(composition().InputError):
            ticket.bind(dict(mode="stop", reason="Unconfirmed"), s.packet)
        self.assertNotIn("stop", self.s.packet["allowed_decisions"])
        self.assertNotIn("stop", ticket.branches)

    def test_loss_is_rejected_even_with_three_real_three_view_records(self):
        cameras = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
        s = SimpleNamespace(
            task=SimpleNamespace(take_action_cnt=7),
            _experience=[
                dict(after_step_id=i, after_images=[dict(camera=c) for c in cameras])
                for i in (4, 6, 7)
            ],
        )
        for steps in (
            [7],
            [7, 7, 7],
            [4, 6],
            [4, 5, 7],
            [4, 6, 8],
            [True, 6, 7],
            [4, 6, 7],
        ):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                validate_stop(
                    s,
                    dict(
                        stop_condition="sustained_target_loss",
                        stop_observation_steps=steps,
                    ),
                )

    def test_default_stop_is_absent_in_every_review_phase(self):
        base = deepcopy(self.s.packet)
        phases = [
            base,
            dict(
                base, owner="gpt", allowed_decisions=["eef", "complete_subtask", "stop"]
            ),
            dict(base, allowed_decisions=["handoff", "retry_successor", "stop"]),
            dict(
                base,
                allowed_decisions=["verify_completion", "correct_successor", "stop"],
            ),
            dict(
                base,
                mixed_control=dict(goals={"right": "acquire"}, entry_step_id=0),
                allowed_decisions=["approve", "edit", "eef", "stop"],
            ),
        ]
        for packet in phases:
            with self.subTest(modes=packet["allowed_decisions"], owner=packet["owner"]):
                filter_decisions(packet)
                ticket = DecisionTicket(packet, composition().tool_specs())
                self.assertNotIn("stop", packet["allowed_decisions"])
                self.assertNotIn("failure_contract", packet)
                self.assertNotIn("stop", ticket.branches)
                with self.assertRaises(InputError):
                    validate_shape(
                        dict(
                            decision=dict(
                                mode="stop",
                                reason="The attempt is terminated by the current instruction; no further motion is authorized.",
                                stop_condition="sustained_target_loss",
                                stop_observation_steps=[packet["step_id"]],
                            )
                        ),
                        ticket.schema,
                    )

    def test_advertising_stop_without_run_criteria_is_a_host_contract_error(self):
        packet = dict(self.s.packet, allowed_decisions=["stop"])
        with self.assertRaises(ControllerContractError):
            DecisionTicket(packet, composition().tool_specs())

    def test_explicit_failure_contract_survives_mixed_and_direct_projection(self):
        contract = dict(
            irreversible_conditions=[
                dict(id="broken", criterion="Visibly broken fixture")
            ]
        )
        del self.s.publish  # Exercise the production publisher and projection chain.
        with patch("event_trigger.failure_contract.configured", return_value=contract):
            for owner in ("system0", "gpt"):
                with self.subTest(owner=owner):
                    self.s.owner = owner
                    self.s.publish("review")
                    tools = composed_tools_double(self.s)
                    self.assertEqual(tools.request["failure_contract"], contract)
                    ticket = DecisionTicket(tools.request, composition().tool_specs())
                    self.assertEqual(
                        ticket.branches["stop"]["properties"]["stop_condition"]["enum"],
                        ["broken"],
                    )
                    valid = dict(
                        decision=dict(
                            mode="stop",
                            reason="Visible broken fixture",
                            stop_condition="broken",
                            stop_observation_steps=[self.s.task.take_action_cnt],
                        )
                    )
                    validate_shape(valid, ticket.schema)
                    for condition, steps in (
                        ("sustained_target_loss", [0]),
                        ("broken", [0, 0, 0]),
                        ("broken", [True]),
                    ):
                        invalid = deepcopy(valid)
                        invalid["decision"].update(
                            stop_condition=condition, stop_observation_steps=steps
                        )
                        with self.assertRaises(InputError):
                            validate_shape(invalid, ticket.schema)

    def test_configured_irreversible_failure_remains_available(self):
        with patch(
            "event_trigger.failure_contract.configured",
            return_value={
                "irreversible_conditions": [
                    dict(id="broken", criterion="Visibly broken fixture")
                ]
            },
        ):
            self.assertEqual(
                validate_stop(
                    self.s, dict(stop_condition="broken", stop_observation_steps=[0])
                ),
                "gpt_irreversible_failure:broken",
            )
            with self.assertRaises(ValueError):
                validate_stop(
                    self.s, dict(stop_condition="broken", stop_observation_steps=[1])
                )
