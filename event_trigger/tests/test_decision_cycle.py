"""Execution boundaries and bound compact decisions, without model/robot mocks hiding dispatch."""

from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image
from event_trigger.policy_agent.robodojo.io import InputError
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from event_trigger.policy_agent.robodojo.skill.decision_loop import run_decision_cycle
from event_trigger.policy_agent.robodojo.skill.evidence_delivery import EvidenceDelivery

if __package__:
    from .support import composition, session_double, composed_tools_double, assessment
else:
    from support import composition, session_double, composed_tools_double, assessment


def compact_assessment():
    return assessment()


class TurnBoundaryTests(unittest.TestCase):
    def run_episode(
        self,
        *,
        fail_dispatch=False,
        reject_once=False,
        compact=False,
        routed=False,
        host_contract_error=False,
        network_failures=0,
        wait_timeout=None,
        budget_total=None,
        reject_always=False,
        host_reject_always=False,
        reject_each_request=False,
        start_timeout=False,
        network_error_message="workspace routing discovery failed",
        provider_refusal=False,
        retire_context=None,
        event_view=False,
    ):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "context").mkdir()
        image = root / "frame.png"
        Image.new("RGB", (8, 8), "blue").save(image)
        packet = dict(
            episode_id="one",
            owner="gpt",
            request_id="request-0",
            step_id=0,
            observation_path=str(root / "observation.json"),
            remaining_steps=10,
            system05=dict(
                instance_id="goal-1", current_subtask="Transfer the selected item"
            ),
            current_state=[0.0] * 14,
            current_eef={
                a: dict(position=[0.0, 0.0, 0.3], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
                for a in ("left", "right")
            },
            images=[
                dict(camera=c, path=str(image))
                for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            ],
            allowed_decisions=["eef", "stop"],
        )
        if routed:
            import shutil
            from event_trigger.paths import SKILL_ROOT

            shutil.copytree(
                SKILL_ROOT / "context", root / "context", dirs_exist_ok=True
            )
            packet["skill_route"] = dict(
                skill="robot-direct-control",
                stage="direct",
                skill_path=str(root / "context/skills/robot-direct-control/SKILL.md"),
            )
            packet["input_guide"] = (
                "Navigation wrapper; the method is the authoritative body"
            )
        target = {
            a: dict(
                position=[0.0, 0.0, 0.3],
                quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                gripper_closed=False,
            )
            for a in ("left", "right")
        }
        packet["failure_contract"] = dict(
            irreversible_conditions=[
                dict(id="synthetic_irreversible", criterion="Synthetic visible failure")
            ]
        )
        commands = [
            dict(
                mode="eef",
                reason="Approach in visible free space",
                steps=2,
                target=target,
            ),
            dict(
                mode="stop",
                reason="Synthetic visible failure",
                stop_condition="synthetic_irreversible",
                stop_observation_steps=[2],
            ),
        ]
        if reject_each_request:
            commands = [
                dict(mode="eef", reason="Incorrect bounds", steps=8, target=target),
                commands[0],
                dict(
                    mode="eef", reason="Incorrect bounds again", steps=9, target=target
                ),
                commands[1],
            ]
        if reject_once or reject_always:
            commands.insert(
                0, dict(mode="eef", reason="Incorrect bounds", steps=8, target=target)
            )
        if reject_always:
            commands.insert(
                1,
                dict(
                    mode="eef",
                    reason="Different invalid bounds",
                    steps=9,
                    target=target,
                ),
            )
        if host_reject_always:
            commands = [
                commands[0],
                deepcopy(commands[0]),
                deepcopy(commands[0]),
                commands[1],
            ]
        test = self

        class Transport:
            def __init__(self):
                self.active = False
                self.requests = []
                self.events = deque()
                self.serial = 0
                self.probes = 0
                self.probe_turn = None

            def request(self, method, params, timeout):
                if method == "thread/read":
                    self.probes += 1
                    test.assertTrue(params["includeTurns"])
                    test.assertEqual(params["threadId"], "thread")
                    if self.probe_turn["status"] != "inProgress":
                        self.active = False
                    return dict(
                        thread=dict(id="thread", turns=[deepcopy(self.probe_turn)])
                    )
                test.assertFalse(self.active)
                test.assertEqual(method, "turn/start")
                self.active = True
                self.requests.append(deepcopy(params))
                self.serial += 1
                turn = "turn-" + str(self.serial)
                if event_view:
                    test.assertNotIn("outputSchema", params)
                    test.assertIn(
                        "decision_contract", json.loads(params["input"][0]["text"])
                    )
                else:
                    test.assertIn("outputSchema", params)
                if retire_context and self.serial == 1:
                    from event_trigger.policy_agent.robodojo.io import DecisionContextRetired

                    error = DecisionContextRetired(
                        1,
                        turn,
                        dict(total=dict(totalTokens=budget_total))
                        if budget_total is not None
                        else None,
                    )
                    if retire_context == "start":
                        self.active = False
                        raise error
                    self.events.append(error)
                    return dict(turn=dict(id=turn))
                if budget_total is not None:
                    self.events.append(
                        dict(
                            method="thread/tokenUsage/updated",
                            params=dict(
                                threadId="thread",
                                turnId=turn,
                                tokenUsage=dict(
                                    total=dict(
                                        totalTokens=budget_total,
                                        inputTokens=budget_total - 10,
                                        cachedInputTokens=budget_total - 20,
                                        outputTokens=10,
                                        reasoningOutputTokens=5,
                                    )
                                ),
                            ),
                        )
                    )
                error = dict(message=network_error_message, codexErrorInfo="other")
                if provider_refusal:
                    error = dict(
                        message="invalid_prompt: prompt was flagged as violating our usage policy"
                    )
                    self.events.append(
                        dict(
                            method="error",
                            params=dict(
                                threadId="thread",
                                turnId=turn,
                                error=error,
                                willRetry=False,
                            ),
                        )
                    )
                    if provider_refusal == "missing_terminal":
                        self.probe_turn = dict(id=turn, status="failed", error=error)
                        self.events.append(
                            TimeoutError("Terminal notification missing")
                        )
                    else:
                        self.events.append(
                            dict(
                                method="turn/completed",
                                params=dict(
                                    threadId="thread",
                                    turn=dict(id=turn, status="failed", error=error),
                                ),
                            )
                        )
                    return dict(turn=dict(id=turn))
                if self.serial <= network_failures:
                    self.events.append(
                        dict(
                            method="error",
                            params=dict(
                                threadId="thread",
                                turnId=turn,
                                error=error,
                                willRetry=False,
                            ),
                        )
                    )
                    self.events.append(
                        dict(
                            method="turn/completed",
                            params=dict(
                                threadId="thread",
                                turn=dict(id=turn, status="failed", error=error),
                            ),
                        )
                    )
                    return dict(turn=dict(id=turn))
                if wait_timeout == "failed" and self.serial == 1:
                    self.probe_turn = dict(id=turn, status="failed", error=error)
                    self.events.append(TimeoutError("Lost terminal notification"))
                    return dict(turn=dict(id=turn))
                if compact and self.serial == 1:
                    self.events.append(
                        dict(
                            method="item/completed",
                            params=dict(
                                threadId="thread",
                                turnId=turn,
                                item=dict(type="contextCompaction"),
                            ),
                        )
                    )
                answer = dict(
                    type="agentMessage",
                    phase="final_answer",
                    text=json.dumps(dict(decision=commands.pop(0))),
                )
                if wait_timeout in ("active", "completed") and self.serial == 1:
                    self.events.append(TimeoutError("Event stream temporarily silent"))
                    self.probe_turn = dict(
                        id=turn,
                        status="inProgress"
                        if wait_timeout == "active"
                        else "completed",
                        items=[answer],
                    )
                    if wait_timeout == "completed":
                        return dict(turn=dict(id=turn))
                self.events.append(
                    dict(
                        method="item/completed",
                        params=dict(threadId="thread", turnId=turn, item=answer),
                    )
                )
                self.events.append(
                    dict(
                        method="turn/completed",
                        params=dict(
                            threadId="thread", turn=dict(id=turn, status="completed")
                        ),
                    )
                )
                if start_timeout and self.serial == 1:
                    self.probe_turn = dict(id=turn, status="inProgress")
                    raise TimeoutError("Lost turn/start RPC receipt")
                return dict(turn=dict(id=turn))

            def next_message(self, timeout):
                value = self.events.popleft()
                if isinstance(value, BaseException):
                    from event_trigger.policy_agent.robodojo.io import DecisionContextRetired

                    if isinstance(value, DecisionContextRetired):
                        self.active = False
                    raise value
                if value["method"] == "turn/completed":
                    self.active = False
                return value

        transport = Transport()
        policy = SimpleNamespace(
            workspace=root,
            agent_workspace=root,
            operation_specs=composition().tool_specs(hybrid_direct=True),
            thread_id="thread",
            transport=transport,
            timeout=5,
            image_max_edge=0,
            _evidence_delivery=EvidenceDelivery(),
            _last_attached_images=None,
        )
        if event_view:
            from event_trigger.launcher.event_presentation import EventPresentation

            policy.event_presentation = EventPresentation(root / "event_delivery")

        class Rollout:
            def __init__(self):
                self.tick = 0
                self.phase = "start"
                self.request = packet
                self.calls = []
                self.session = SimpleNamespace(_resolved_request_ids=set())

            def next_call(self):
                return dict(tool="robodojo_start", task="generic", output_dir=str(root))

            def start(self, **kw):
                test.assertFalse(transport.active)
                test.assertEqual(len(transport.requests), 0)
                self.phase = "act"
                return self.request

            def act(self, observation_path, response):
                test.assertFalse(transport.active)
                test.assertIsNone(policy._active_turn_id)
                self.calls.append(response)
                if host_contract_error:
                    from event_trigger.policy_agent.robodojo.io import ControllerContractError

                    raise ControllerContractError("Host approval mapping is missing")
                if host_reject_always and len(self.calls) <= 2:
                    raise InputError(
                        "Decision contradicts the current execution contract"
                    )
                if fail_dispatch:
                    self.tick += 1
                    raise TimeoutError("ACK receipt uncertain")
                if response["mode"] == "stop":
                    self.phase = "done"
                    return dict(rollout_finished=True)
                self.tick += response["steps"]
                self.request = deepcopy(self.request)
                self.request.update(
                    step_id=self.tick, request_id="request-" + str(self.tick)
                )
                return self.request

        rollout = Rollout()
        if provider_refusal:
            # User cancellation breaks the local hold; the provider refusal
            # neither closes the scene nor starts another model request.
            with patch(
                "event_trigger.policy_agent.robodojo.skill.decision_loop.time.sleep",
                side_effect=KeyboardInterrupt("operator stop"),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_decision_cycle(policy, rollout)
            self.assertEqual(len(transport.requests), 1)
            self.assertEqual((rollout.tick, rollout.calls), (0, []))
            self.assertFalse(transport.active)
            self.assertIsNone(policy._active_turn_id)
            self.assertEqual(rollout.phase, "act")
            blocked = json.loads((root / "provider_blocked.json").read_text())
            self.assertEqual(blocked["request_id"], "request-0")
            self.assertEqual(blocked["turn_id"], "turn-1")
            self.assertTrue(blocked["scene_retained"])
            self.assertFalse(blocked["automatic_model_retry"])
            self.assertFalse((root / "result.json").exists())
        elif reject_always or host_reject_always:
            run_decision_cycle(policy, rollout)
            self.assertEqual(len(transport.requests), 4)
            self.assertEqual(rollout.tick, 2)
            self.assertEqual(len(rollout.calls), 4 if host_reject_always else 2)
            receipt = json.loads((root / "decision_0001.json").read_text())
            self.assertEqual(receipt["status"], "rejected_before_execution")
            self.assertEqual(receipt["physical_actions"], 0)
            first = [json.loads(x["input"][0]["text"]) for x in transport.requests[:3]]
            self.assertTrue(all(x["step_id"] == 0 for x in first))
            self.assertEqual(len({x["request_id"] for x in first}), 1)
        elif host_contract_error:
            from event_trigger.policy_agent.robodojo.io import ControllerContractError

            with self.assertRaises(ControllerContractError):
                run_decision_cycle(policy, rollout)
            self.assertEqual(len(transport.requests), 1)
            self.assertEqual(rollout.tick, 0)
            receipt = json.loads((root / "decision_0000.json").read_text())
            self.assertEqual(receipt["status"], "host_contract_error")
        elif budget_total is not None:
            from event_trigger.policy_agent.robodojo.skill.decision_loop import (
                TokenBudgetExceeded,
            )

            with self.assertRaises(TokenBudgetExceeded) as stopped:
                run_decision_cycle(policy, rollout)
            self.assertEqual(stopped.exception.total_tokens, budget_total)
            self.assertEqual(len(transport.requests), 1)
            self.assertEqual(rollout.calls, [])
            self.assertEqual(rollout.tick, 0)
        elif fail_dispatch:
            with self.assertRaises(TimeoutError):
                run_decision_cycle(policy, rollout)
            self.assertEqual(len(rollout.calls), 1)
            receipt = json.loads((root / "decision_0000.json").read_text())
            self.assertEqual(receipt["status"], "uncertain_do_not_replay")
        else:
            with patch("event_trigger.policy_agent.robodojo.skill.decision_loop.time.sleep"):
                run_decision_cycle(policy, rollout)
            self.assertEqual(len(rollout.calls), 2)
            self.assertEqual(rollout.tick, 2)
            if retire_context:
                first = json.loads(transport.requests[0]["input"][0]["text"])
                fresh = json.loads(transport.requests[1]["input"][0]["text"])
                self.assertEqual(first["request_id"], fresh["request_id"])
                self.assertEqual(first["step_id"], fresh["step_id"])
                self.assertEqual(first["current_eef"], fresh["current_eef"])
                self.assertIn("input_guide", fresh)
                self.assertEqual(fresh["evidence_delivery"]["reused_blocks"], 0)
                self.assertEqual(
                    len(
                        [
                            p
                            for p in transport.requests[1]["input"]
                            if p["type"] == "image"
                        ]
                    ),
                    3,
                )
                self.assertEqual(len(transport.requests), 3)
        notes = root / "NOTES.md"
        if (
            fail_dispatch
            or host_contract_error
            or budget_total is not None
            or provider_refusal
        ):
            self.assertFalse(
                notes.exists(),
                "Unacknowledged operations must not become working memory",
            )
        else:
            saved = notes.read_text()
            self.assertEqual(saved.count("<!-- accepted-decision:"), 2)
            self.assertIn('"executed_steps":2', saved)
            self.assertNotIn("Incorrect bounds", saved)
        self.assertEqual({p["threadId"] for p in transport.requests}, {"thread"})
        images = [i for i in transport.requests[0]["input"] if i["type"] == "image"]
        self.assertEqual(len(images), 3)
        self.assertTrue(
            all((i["url"].startswith("data:image/png;base64,") for i in images))
        )
        delivered = json.loads(transport.requests[0]["input"][0]["text"])
        access = (
            delivered["standing_context"]["evidence_access"]
            if event_view
            else delivered["evidence_access"]
        )
        self.assertTrue(Path(access["python_executable"]).is_file())
        return transport

    def test_turn_finishes_before_every_physical_dispatch(self):
        self.run_episode()

    def test_event_view_preserves_native_turn_and_execution_boundaries(self):
        transport = self.run_episode(event_view=True)
        self.assertEqual(len(transport.requests), 2)

    def test_event_view_invalid_decision_still_executes_zero_actions(self):
        transport = self.run_episode(event_view=True, reject_once=True)
        self.assertEqual(len(transport.requests), 3)

    def test_event_view_active_wait_only_probes_same_turn(self):
        transport = self.run_episode(event_view=True, wait_timeout="active")
        self.assertEqual((len(transport.requests), transport.probes), (2, 1))

    def test_event_view_uncertain_dispatch_is_not_replayed(self):
        self.run_episode(event_view=True, fail_dispatch=True)

    def test_event_view_budget_update_still_prevents_motion(self):
        with patch.dict("os.environ", CODEX_MAX_TOTAL_TOKENS="100"):
            self.run_episode(event_view=True, budget_total=110)

    def test_retired_pending_context_redelivers_before_start_without_motion(self):
        self.run_episode(retire_context="start", routed=True)

    def test_retired_delivered_context_rebuilds_exact_request_before_execution(self):
        self.run_episode(retire_context="await", routed=True)

    def test_compaction_cost_checks_budget_before_redelivery(self):
        with patch.dict("os.environ", CODEX_MAX_TOTAL_TOKENS="100"):
            self.run_episode(retire_context="start", budget_total=110)

    def test_budget_update_stops_before_dispatch_or_another_model_turn(self):
        for total in (20_000_000, 20_150_000):
            with (
                self.subTest(total=total),
                patch.dict("os.environ", CODEX_MAX_TOTAL_TOKENS="20000000"),
            ):
                self.run_episode(budget_total=total)

    def test_routing_errors_retry_same_observation_beyond_previous_count_limit(self):
        transport = self.run_episode(network_failures=22)
        self.assertEqual(len(transport.requests), 24)
        inputs = [json.loads(p["input"][0]["text"]) for p in transport.requests[:23]]
        self.assertTrue(all(row["step_id"] == 0 for row in inputs))
        self.assertEqual(
            {
                json.dumps(p["outputSchema"], sort_keys=True)
                for p in transport.requests[:23]
            },
            {json.dumps(transport.requests[0]["outputSchema"], sort_keys=True)},
        )

    def test_timeout_does_not_restart_an_active_turn_or_dispatch_twice(self):
        transport = self.run_episode(wait_timeout="active")
        self.assertEqual((len(transport.requests), transport.probes), (2, 1))

    def test_start_timeout_recovers_same_turn_before_exact_single_dispatch(self):
        transport = self.run_episode(start_timeout=True)
        self.assertEqual((len(transport.requests), transport.probes), (2, 1))

    def test_provider_read_timeouts_retry_after_confirmed_terminal_failure(self):
        transport = self.run_episode(
            network_failures=22, network_error_message="ReadTimeout"
        )
        self.assertEqual(len(transport.requests), 24)
        inputs = [json.loads(p["input"][0]["text"]) for p in transport.requests[:23]]
        self.assertTrue(all(row["step_id"] == 0 for row in inputs))

    def test_explicit_provider_refusal_retains_episode_without_retry_motion_or_task_outcome(
        self,
    ):
        self.run_episode(provider_refusal=True)

    def test_provider_refusal_recovers_missing_terminal_before_holding(self):
        transport = self.run_episode(provider_refusal="missing_terminal")
        self.assertEqual(transport.probes, 1)

    def test_transient_api_rejection_retries_the_same_request_without_motion(self):
        transport = self.run_episode(
            network_failures=22, network_error_message="HTTP 429 temporarily overloaded"
        )
        self.assertEqual(len(transport.requests), 24)

    def test_missing_failed_terminal_event_is_recovered_before_retry(self):
        transport = self.run_episode(wait_timeout="failed")
        self.assertEqual((len(transport.requests), transport.probes), (3, 1))

    def test_missing_success_terminal_event_does_not_repeat_inference(self):
        transport = self.run_episode(wait_timeout="completed")
        self.assertEqual((len(transport.requests), transport.probes), (2, 1))

    def test_host_contract_failure_does_not_request_another_model_judgment(self):
        self.run_episode(host_contract_error=True)

    def test_uncertain_physics_is_not_retried(self):
        self.run_episode(fail_dispatch=True)

    def test_bad_decision_executes_zero_and_uses_same_thread_without_duplicate_images(
        self,
    ):
        transport = self.run_episode(reject_once=True)
        self.assertFalse(
            any((i["type"] == "image" for i in transport.requests[1]["input"]))
        )

    def test_repeated_schema_rejection_corrects_same_ticket_before_any_motion(self):
        self.run_episode(reject_always=True)

    def test_repeated_zero_action_input_rejection_corrects_before_factual_notes(self):
        self.run_episode(host_reject_always=True)

    def test_new_accepted_request_has_independent_correction_context(self):
        transport = self.run_episode(reject_each_request=True)
        self.assertEqual(len(transport.requests), 4)

    def test_compaction_recovers_current_images_on_next_turn(self):
        transport = self.run_episode(compact=True, reject_once=True)
        self.assertEqual(
            sum((i["type"] == "image" for i in transport.requests[1]["input"])), 3
        )

    def test_instructions_are_not_repeated_on_an_unchanged_validation_retry(self):
        transport = self.run_episode(routed=True, reject_once=True)
        first = json.loads(transport.requests[0]["input"][0]["text"])
        second = json.loads(transport.requests[1]["input"][0]["text"])
        self.assertIn("# RMBench direct execution", first["input_guide"])
        self.assertNotIn("Navigation wrapper", first["input_guide"])
        self.assertNotIn("input_guide", second)
        self.assertFalse(second["skill_route"]["instructions_on_entry"])

    def test_compaction_restores_current_method_evidence_and_images_in_same_thread(
        self,
    ):
        transport = self.run_episode(routed=True, compact=True, reject_once=True)
        second = json.loads(transport.requests[1]["input"][0]["text"])
        self.assertIn("# RMBench direct execution", second["input_guide"])
        from event_trigger.paths import SKILL_ROOT

        shared = (
            SKILL_ROOT
            / "context/skills/robot-hybrid-router/references/input-contract.md"
        )
        self.assertIn(shared.read_text(), second["input_guide"])
        self.assertEqual(second["evidence_delivery"]["reused_blocks"], 0)
        self.assertEqual(
            sum((i["type"] == "image" for i in transport.requests[1]["input"])), 3
        )
        self.assertEqual({p["threadId"] for p in transport.requests}, {"thread"})
