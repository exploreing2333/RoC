from __future__ import annotations
from event_trigger import bindings
from event_trigger.paths import PROJECT_ROOT, AGENT_ROOT

GPT_ROOT = AGENT_ROOT
ROLE = ""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import traceback
from event_trigger.engine.hybrid_session import HybridDirectSession
from event_trigger.engine.actor_observation import actor_observation
from event_trigger.engine.combined_session import (
    DEFAULT_RUN_DIR,
    DEFAULT_CHECKPOINT,
    DEFAULT_PROGRESS_CONFIG,
    _json_default,
)
from event_trigger.policy_agent.robot_control.isolation import build_jail, own_agent_workspace
from event_trigger.policy_agent.robodojo.skill.transport import StdioAppServer
from event_trigger.policy_agent.robodojo.skill import run as framework
from event_trigger.policy_agent.robodojo.skill.decision_loop import TokenBudgetExceeded
from event_trigger.policy_agent.robodojo.io import InputError, write_json


def cleanup_episode(worker, rollout, native, out, public, credentials):
    """Attempt every cleanup stage, including archival after a flush failure."""
    from event_trigger.history_io import copy_episode_tree

    failures = []

    def attempt(stage, operation):
        try:
            operation()
        except BaseException as error:
            failures.append(
                dict(stage=stage, error_type=type(error).__name__, error=str(error))
            )
            traceback.print_exc()

    if worker is not None:
        attempt("actor_close", worker.close)
        if getattr(worker, "accounting", None) is not None:
            attempt("usage_finalize", worker.accounting.close)
    if rollout is not None:
        attempt("session_close", rollout.session.close)
    if native.exists():
        attempt("episode_archive", lambda: copy_episode_tree(native, out / "episode"))
        attempt(
            "workspace_archive",
            lambda: shutil.copytree(
                public / "agent", out / "policy_workspace", dirs_exist_ok=True
            ),
        )
    if credentials.exists():
        attempt("credentials_remove", lambda: shutil.rmtree(credentials))
    if failures:
        attempt(
            "cleanup_receipt",
            lambda: write_json(out / "cleanup_failure.json", dict(errors=failures)),
        )
    return failures


def tool_specs(method="gpt_only", *, hybrid_direct=True):
    from copy import deepcopy

    specs = deepcopy(
        [
            {
                "type": "function",
                "name": "robodojo_start",
                "description": "Start one supervised episode; returns native instruction, real RGB and model diagnostics.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string"},
                        "output_dir": {"type": "string"},
                    },
                    "required": ["task", "output_dir"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "robodojo_act",
                "description": "Review actual SYSTEM0 intent; choose an approved exact prefix, local edit/eef correction, ordinary System0 delegation or exclusive direct. Prefixes and corrections freshly replan after execution. Whole System05 completion/exact initial-joint return gates direct handoff.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "observation_path": {"type": "string"},
                        "response": {
                            "type": "object",
                            "properties": {
                                "mode": {
                                    "type": "string",
                                    "enum": [
                                        "keep_system0",
                                        "approve",
                                        "edit",
                                        "takeover",
                                        "eef",
                                        "return_initial_joints",
                                        "complete_subtask",
                                        "handoff",
                                        "retry_successor",
                                        "repair_semantics",
                                        "stop",
                                    ],
                                },
                                "request_id": {"type": "string"},
                                "reason": {"type": "string"},
                                "steps": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "description": "approve: 1..32 aligned exact candidate commands; select a shorter prefix for closer observation; mixed edit/eef: 1..5 real ACKs; exclusive Direct until_target=true: 1..32-ACK waypoint budget. keep_system0 and takeover do not take steps.",
                                },
                                "target": {
                                    "type": "object",
                                    "properties": {
                                        "left": {
                                            "type": "object",
                                            "properties": {
                                                "position": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 3,
                                                    "maxItems": 3,
                                                },
                                                "quaternion_wxyz": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 4,
                                                    "maxItems": 4,
                                                },
                                            },
                                            "required": ["position", "quaternion_wxyz"],
                                            "additionalProperties": False,
                                        },
                                        "right": {
                                            "type": "object",
                                            "properties": {
                                                "position": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 3,
                                                    "maxItems": 3,
                                                },
                                                "quaternion_wxyz": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 4,
                                                    "maxItems": 4,
                                                },
                                            },
                                            "required": ["position", "quaternion_wxyz"],
                                            "additionalProperties": False,
                                        },
                                    },
                                    "required": ["left", "right"],
                                    "additionalProperties": False,
                                },
                                "edit": {
                                    "type": "object",
                                    "properties": {
                                        "left": {
                                            "type": "object",
                                            "properties": {
                                                "delta_position": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 3,
                                                    "maxItems": 3,
                                                },
                                                "delta_rotation_vector": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 3,
                                                    "maxItems": 3,
                                                },
                                                "gripper": {
                                                    "type": "string",
                                                    "enum": ["keep", "open", "closed"],
                                                },
                                            },
                                            "required": [
                                                "delta_position",
                                                "delta_rotation_vector",
                                                "gripper",
                                            ],
                                            "additionalProperties": False,
                                        },
                                        "right": {
                                            "type": "object",
                                            "properties": {
                                                "delta_position": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 3,
                                                    "maxItems": 3,
                                                },
                                                "delta_rotation_vector": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                    "minItems": 3,
                                                    "maxItems": 3,
                                                },
                                                "gripper": {
                                                    "type": "string",
                                                    "enum": ["keep", "open", "closed"],
                                                },
                                            },
                                            "required": [
                                                "delta_position",
                                                "delta_rotation_vector",
                                                "gripper",
                                            ],
                                            "additionalProperties": False,
                                        },
                                    },
                                    "required": ["left", "right"],
                                    "additionalProperties": False,
                                    "description": "Mixed edit: 1..5 candidate steps, separate world-frame offsets <=.05m/.35rad per arm. Zero/keep preserves that arm trajectory and continuous opening; it does not freeze the arm.",
                                },
                                "evidence": {
                                    "type": "object",
                                    "properties": {
                                        "reason": {"type": "string"},
                                        "observation_paths": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                        },
                                        "instance_id": {"type": "string"},
                                        "entire_subtask_complete": {"type": "boolean"},
                                        "requirements": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "description": {"type": "string"},
                                                    "satisfied": {"type": "boolean"},
                                                },
                                                "required": [
                                                    "description",
                                                    "satisfied",
                                                ],
                                                "additionalProperties": True,
                                            },
                                        },
                                    },
                                    "additionalProperties": True,
                                },
                                "completed": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "advance": {"type": "boolean"},
                                "proposal_id": {"type": "string"},
                                "gripper_commands": {
                                    "type": "object",
                                    "properties": {
                                        "left": {
                                            "type": "string",
                                            "enum": ["hold", "open", "close"],
                                        },
                                        "right": {
                                            "type": "string",
                                            "enum": ["hold", "open", "close"],
                                        },
                                    },
                                    "additionalProperties": False,
                                    "description": "Omitted arm or omitted map holds its current continuous command; explicit open/close changes it.",
                                },
                                "assessment": {
                                    "type": "object",
                                    "properties": {
                                        "current_subgoal": {"type": "string"},
                                        "execution_evidence": {"type": "string"},
                                        "expected_next_intent": {"type": "string"},
                                        "predicted_next_intent": {"type": "string"},
                                        "intent_evidence": {"type": "string"},
                                        "task_progress": {
                                            "type": "object",
                                            "properties": {
                                                "verified_completed": {
                                                    "type": "array",
                                                    "items": {"type": "string"},
                                                },
                                                "currently_attempting": {
                                                    "type": "string"
                                                },
                                                "remaining": {
                                                    "type": "array",
                                                    "items": {"type": "string"},
                                                },
                                            },
                                            "required": [
                                                "verified_completed",
                                                "currently_attempting",
                                                "remaining",
                                            ],
                                            "additionalProperties": False,
                                        },
                                        "execution_status": {
                                            "type": "string",
                                            "enum": [
                                                "not_started",
                                                "progressing",
                                                "failed",
                                                "uncertain",
                                                "recovered",
                                            ],
                                        },
                                        "intent_status": {
                                            "type": "string",
                                            "enum": [
                                                "aligned",
                                                "misaligned",
                                                "uncertain",
                                            ],
                                        },
                                    },
                                    "required": [
                                        "task_progress",
                                        "current_subgoal",
                                        "execution_status",
                                        "execution_evidence",
                                        "expected_next_intent",
                                        "predicted_next_intent",
                                        "intent_status",
                                        "intent_evidence",
                                    ],
                                    "additionalProperties": False,
                                    "description": "Task-outcome and candidate-intent assessment. Compare last actual execution separately from next actual chunk. Contact evidence uses involved wrists, object/fingers/support and candidate intent. Uncertainty alone does not authorize correction. The actual reviewed System05 goal remains the whole-goal objective.",
                                },
                            },
                            "required": ["mode", "request_id", "reason"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["observation_path", "response"],
                    "additionalProperties": False,
                },
            },
        ]
    )
    from event_trigger.interaction_intent import (
        PRESS_ARMS_SCHEMA,
        PRESS_PREPARATION_ARMS_SCHEMA,
        LOADING_DIRECTIONS_SCHEMA,
        PRESS_ACTUATION_SCHEMA,
        press_action_schema,
    )

    response_schema = specs[1]["inputSchema"]["properties"]["response"]["properties"]
    response_schema["press_actuation_steps"] = deepcopy(PRESS_ACTUATION_SCHEMA)
    response_schema["press_actions"] = press_action_schema()
    response_schema["press_preparation_arms"] = deepcopy(PRESS_PREPARATION_ARMS_SCHEMA)
    response_schema["loading_directions"] = deepcopy(LOADING_DIRECTIONS_SCHEMA)
    from .press_recovery import schema as press_recovery_schema

    response_schema["press_retreat"] = press_recovery_schema()
    from .press_lowpoint import schema as low_schema

    response_schema["press_low_decision"] = low_schema()
    from .press_transaction import schema as after_press_schema

    response_schema["after_press_successor"] = after_press_schema()
    response_schema["rejected_successor_id"] = dict(type="string")
    response_schema["interaction_outcome"] = dict(
        type="object",
        properties={
            "acquired_arms": dict(
                type="array",
                items=dict(type="string", enum=["left", "right"]),
                uniqueItems=True,
            ),
            "release_outcomes": dict(
                type="object",
                properties={
                    arm: dict(type="string", enum=["released", "retained"])
                    for arm in ("left", "right")
                },
                additionalProperties=False,
            ),
            "press_actuation_steps": deepcopy(PRESS_ACTUATION_SCHEMA),
        },
        additionalProperties=False,
        description="Optional verified OLD interaction outcome combined with this exact next prefix/correction. Never a predicted result.",
    )
    response_schema["mode"]["enum"].extend(
        (
            "resume_system0",
            "correct_successor",
            "accept_transition",
            "accept_policy_transition",
            "verify_completion",
            "withdraw_completion",
        )
    )
    response_schema["until_target"] = dict(
        type="boolean",
        description="Direct only: steps is a maximum budget toward one fixed target; stop at measured arrival or execution failure. Arrival is not task success.",
    )
    response_schema["transport_waypoints"] = dict(
        type="array",
        minItems=1,
        maxItems=7,
        items=deepcopy(response_schema["target"]),
        description="Direct until_target only: explicit pose waypoints after target share one 1..32 ACK budget. Each leg <=5cm/0.35rad; preserve current gripper commands. Use a justified clear route, ending before an outcome-dependent decision. No automatic resume.",
    )
    from .direct_release import schema as endpoint_release_schema

    response_schema["release_at_target"] = endpoint_release_schema()
    for pose in response_schema["transport_waypoints"]["items"]["properties"].values():
        pose["properties"]["gripper_closed"] = dict(type="boolean")
        pose["required"].append("gripper_closed")
    response_schema["current_subtask"] = dict(
        type="string",
        minLength=1,
        description="Explicit semantic correction: correct_successor after three proposals, or offered repair_semantics for a wrong unfinished current goal. Preserve verified completed memory.",
    )
    specs[1]["inputSchema"]["properties"]["response"]["properties"]["press_arms"] = (
        deepcopy(PRESS_ARMS_SCHEMA)
    )
    specs[1]["inputSchema"]["properties"]["response"]["properties"]["acquired_arms"] = (
        deepcopy(PRESS_ARMS_SCHEMA)
    )
    specs[1]["inputSchema"]["properties"]["response"]["properties"][
        "release_outcomes"
    ] = dict(
        type="object",
        properties={
            arm: dict(type="string", enum=["released", "retained"])
            for arm in ("left", "right")
        },
        additionalProperties=False,
    )
    return specs


class EpisodeTools:
    def __init__(self, output, seed, episode_index, notes, *, task_name):
        self.output = output
        self.task_name = str(task_name)
        self.session = HybridDirectSession(
            output=output,
            seed=seed,
            episode_index=episode_index,
            run_dir=DEFAULT_RUN_DIR,
            checkpoint=DEFAULT_CHECKPOINT,
            progress_config=DEFAULT_PROGRESS_CONFIG,
            system0_review_prefix=32,
            policy_notes=notes,
            task_name=self.task_name,
        )
        self.phase = "start"
        self.tick = 0
        self.counters = {}
        self.request = None
        self.observation_path = None
        self.result = None
        self._actor_segments_delivered = 0

    def next_call(self):
        if self.phase == "start":
            return dict(
                tool="robodojo_start", task=self.task_name, output_dir=str(self.output)
            )
        if self.phase == "done":
            return None
        return dict(
            tool="robodojo_act",
            observation_path=str(self.observation_path),
            response="Choose one allowed decision from latest RGB/history and current ownership",
        )

    def _packet(self, reply):
        self.result = reply.get("result")
        self.tick = int(self.session.task.take_action_cnt)
        self.counters = dict(
            review_calls=len(self.session.reviews),
            gpt_eef_steps=sum(
                (
                    s.get("executed_steps", 0)
                    for s in self.session.segments
                    if s["source"] == "GPT_ACTION"
                )
            ),
            system0_steps=sum(
                (
                    s.get("executed_steps", 0)
                    for s in self.session.segments
                    if s["source"] == "SYSTEM0_POLICY"
                )
            ),
            takeovers=len(self.session.takeovers),
        )
        if isinstance(self.session, HybridDirectSession):
            self.counters["gpt_edited_steps"] = sum(
                (
                    s.get("executed_steps", 0)
                    for s in self.session.segments
                    if s["source"] == "GPT_SYSTEM0_EDIT"
                )
            )
        if self.result is not None:
            self.phase = "done"
            return dict(
                result=self.result,
                rollout_finished=True,
                images=[],
                next_call=None,
                counters=self.counters,
            )
        self.phase = "act"
        packet = json.loads(json.dumps(reply["packet"], default=_json_default))
        self.observation_path = (
            self.output
            / "observations"
            / f"{self.session.observation_index - 1:04d}"
            / "observation.json"
        )
        packet.update(
            observation_path=str(self.observation_path),
            counters=self.counters,
            rollout_finished=False,
            next_call=self.next_call(),
        )
        if isinstance(self.session, HybridDirectSession):
            full_path = self.observation_path.with_name("observation_full.json")
            write_json(full_path, packet)
            packet = actor_observation(
                packet,
                policy_history=self.session._policy_history,
                transitions=self.session._experience,
                delivered_segments=self._actor_segments_delivered,
                full_observation_path=full_path,
            )
            self._actor_segments_delivered = len(self.session._policy_history)
        self.request = packet
        write_json(self.observation_path, packet)
        write_json(self.output / "latest.json", packet)
        receipts = []
        for item in packet["images"]:
            path = Path(item["path"])
            receipts.append(
                dict(
                    camera=item["camera"],
                    path=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        with (self.output / "policy_image_delivery.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        request_id=packet["request_id"],
                        step_id=self.tick,
                        observation_path=str(self.observation_path),
                        images=receipts,
                    )
                )
                + "\n"
            )
        return packet

    def start(self, task, output_dir):
        if (
            task != self.task_name
            or Path(output_dir) != self.output
            or self.phase != "start"
        ):
            raise InputError("Unexpected task/output or duplicate episode start")
        return self._packet(dict(result=None, packet=self.session.setup()))

    def act(self, observation_path, response=None, **flat_response):
        if flat_response:
            raise InputError("Use the structured response object")
        if self.phase != "act" or observation_path != str(self.observation_path):
            raise InputError("Stale observation path")
        if (
            not isinstance(response, dict)
            or response.get("request_id") != self.session.request_id
        ):
            raise InputError("Current response/request_id required")
        if set(response) - {
            "mode",
            "request_id",
            "reason",
            "steps",
            "target",
            "evidence",
            "completed",
            "advance",
            "proposal_id",
            "gripper_commands",
            "edit",
            "assessment",
            "press_arms",
            "press_preparation_arms",
            "loading_directions",
            "press_actions",
            "press_retreat",
            "press_low_decision",
            "release_outcomes",
            "acquired_arms",
            "press_actuation_steps",
            "current_subtask",
            "interaction_outcome",
            "after_press_successor",
            "rejected_successor_id",
            "until_target",
            "transport_waypoints",
            "release_at_target",
        }:
            raise InputError("Unknown fields are not part of the hybrid interface")
        if ("transport_waypoints" in response or "release_at_target" in response) and (
            response.get("mode") != "eef"
            or self.session.owner != "gpt"
            or response.get("until_target") is not True
        ):
            raise InputError(
                "Transport waypoints require exclusive Direct until_target=true"
            )
        if "until_target" in response and (
            response.get("mode") != "eef" or self.session.owner != "gpt"
        ):
            raise InputError(
                "until_target is available only during exclusive Direct EEF control"
            )
        if response.get("press_retreat") is not None and (
            response.get("mode") != "eef" or self.session.owner != "system0"
        ):
            raise InputError("Combined press retreat is a local EEF correction only")
        if "after_press_successor" in response and response.get("mode") not in (
            "approve",
            "edit",
            "eef",
        ):
            raise InputError(
                "Conditional successor is available only with reviewed press motion"
            )
        if (
            "rejected_successor_id" in response
            and response.get("mode") != "complete_subtask"
            and not (
                response.get("mode") in ("approve", "edit", "eef")
                and response.get("interaction_outcome") is not None
            )
        ):
            raise InputError(
                "Successor rejection requires completion or a combined interaction continuation"
            )
        reason = response.get("reason", "")
        if not isinstance(reason, str) or not reason.strip():
            raise InputError("Evidence-based public reason required")
        request_id = response["request_id"]
        mode = response.get("mode")
        if "current_subtask" in response and mode not in (
            "correct_successor",
            "repair_semantics",
        ):
            raise InputError(
                "Replacement stage text requires an explicit semantic correction"
            )
        if mode not in (
            "keep_system0",
            "accept_transition",
            "verify_completion",
            "complete_subtask",
        ) and any(
            key in response
            for key in ("release_outcomes", "acquired_arms", "press_actuation_steps")
        ):
            raise InputError("Interaction outcomes are supplied only at handback")
        before = self.tick
        from .press_continuation import offered

        prefix_handback = (
            mode == "keep_system0"
            and bool(self.session.packet.get("mixed_control"))
            and not offered(self.session.packet)
        )
        if (
            mode not in ("approve", "eef", "edit")
            and not prefix_handback
            and "steps" in response
        ):
            raise InputError(
                "Steps require a prefix, correction or active interaction handback"
            )
        if "interaction_outcome" in response and (
            mode not in ("approve", "edit", "eef")
            or not self.session.packet.get("mixed_control")
        ):
            raise InputError(
                "Combined outcomes require an active interaction and next prefix/correction"
            )
        if mode != "edit" and "edit" in response:
            raise InputError("Candidate offsets are available only in edit")
        try:
            if mode not in self.session.packet["allowed_decisions"]:
                raise ValueError("Decision is not allowed in the current control phase")
            if mode == "approve":
                reply = self.session.run_approved_policy(response)
            elif mode == "keep_system0":
                reply = self.session.run_mixed_keep(response)
            elif mode == "edit":
                reply = self.session.run_mixed_correction(response)
            elif mode == "takeover":
                reply = self.session.start_mixed_takeover(response)
            elif mode == "eef":
                reply = (
                    self.session.run_mixed_correction(response)
                    if self.session.owner == "system0"
                    else self.session.run_gpt_eef(response)
                )
            elif mode == "resume_system0":
                reply = self.session.resume_system0(
                    request_id=request_id, reason=reason, evidence=response["evidence"]
                )
            elif mode == "return_initial_joints":
                reply = self.session.return_initial_joints(
                    request_id=request_id,
                    reason=reason,
                    evidence=response.get("evidence"),
                )
            elif mode == "complete_subtask":
                scope = self.session._mixed_grasp_scope()
                if scope and self.tick > scope["entry_step_id"]:
                    reply = self.session.run_completed_transition(response)
                else:
                    if any(
                        key in response
                        for key in (
                            "assessment",
                            "acquired_arms",
                            "release_outcomes",
                            "press_actuation_steps",
                        )
                    ):
                        raise ValueError(
                            "Interaction outcome fields require an executed mixed window"
                        )
                    reply = self.session.complete_subtask(
                        request_id=request_id,
                        reason=reason,
                        evidence=response.get("evidence"),
                        completed=response.get("completed"),
                        rejected_successor_id=response.get("rejected_successor_id"),
                    )
            elif mode in (
                "accept_transition",
                "accept_policy_transition",
                "verify_completion",
            ):
                reply = self.session.run_completed_transition(response)
            elif mode == "handoff":
                reply = self.session.handoff(
                    request_id=request_id,
                    reason=reason,
                    evidence=response.get("evidence"),
                    proposal_id=response.get("proposal_id"),
                )
            elif mode == "correct_successor":
                reply = self.session.correct_successor(
                    request_id=request_id,
                    reason=reason,
                    evidence=response.get("evidence"),
                    proposal_id=response.get("proposal_id"),
                    current_subtask=response.get("current_subtask"),
                )
            elif mode == "retry_successor":
                reply = self.session.retry_successor(
                    request_id=request_id,
                    reason=reason,
                    evidence=response.get("evidence"),
                )
            elif mode == "withdraw_completion":
                reply = self.session.withdraw_completion(
                    request_id=request_id,
                    reason=reason,
                    evidence=response.get("evidence"),
                    proposal_id=response.get("proposal_id"),
                )
            elif mode == "repair_semantics":
                if response.get("advance") is not False:
                    raise ValueError(
                        "Semantic repair retains the current canonical stage"
                    )
                reply = self.session.repair_semantics(
                    request_id=request_id,
                    reason=reason,
                    evidence=response.get("evidence"),
                    next_text=response.get(
                        "current_subtask",
                        self.session._condition_summary()["current_subtask"],
                    ),
                    completed=response.get("completed"),
                    advance=False,
                )
            elif mode == "stop":
                self.session._check_evidence(response.get("evidence"))
                from event_trigger.failure_contract import validate_stop

                stop_reason = validate_stop(self.session, response["evidence"])
                self.session._record_review(
                    request_id=request_id, decision="stop_incomplete", reason=reason
                )
                self.session.history[-1]["response"]["evidence"] = response["evidence"]
                reply = dict(
                    packet=None,
                    result=self.session._finish(
                        stop_reason + ": " + reason, early_stop=True
                    ),
                )
            else:
                raise ValueError("Unexpected response mode")
        except (ValueError, KeyError, TypeError) as error:
            if (
                int(self.session.task.take_action_cnt) == before
                and request_id not in self.session._resolved_request_ids
            ):
                raise InputError(str(error)) from error
            raise
        return self._packet(reply)


def finish_token_budget(worker, rollout, out, error):
    """End generation before finalizing a budget-stopped scene and its video."""
    if worker is not None:
        worker.close()
    receipt = dict(
        reason="gpt_token_budget_exhausted",
        limit=error.limit,
        total_tokens=error.total_tokens,
        step_id=0 if rollout is None else rollout.tick,
        classification="episode_token_budget",
        context_truncated_at_committed_stages=True,
        total_tokens_include_cached_input=True,
    )
    write_json(out / "TOKEN_BUDGET_STOP.json", receipt)
    if rollout is not None and rollout.session.started:
        result = (
            rollout.result
            if rollout.session.finished
            else rollout.session._finish("gpt_token_budget_exhausted", early_stop=True)
        )
        if result is not None:
            result = dict(result, token_budget=receipt)
            rollout.result = result
            write_json(out / "result.json", result)


def main():
    parser = argparse.ArgumentParser(
        description="Run one persistent hybrid control episode"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jail", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--operator-guidance-file", type=Path)
    parser.add_argument(
        "--role-file",
        type=Path,
        help="Use this exact policy role text instead of the built-in role.",
    )
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--effort", default="xhigh")
    parser.add_argument("--codex", type=Path, default=Path("/usr/local/bin/codex"))
    parser.add_argument(
        "--auth-file", type=Path, default=Path.home() / ".codex/auth.json"
    )
    args = parser.parse_args()
    framework.MODEL = args.model
    framework.EFFORT = args.effort
    role = args.role_file.resolve().read_text() if args.role_file is not None else ROLE
    if not role.strip():
        parser.error("--role-file must contain non-empty text")
    operator_guidance = ""
    if args.operator_guidance_file is not None:
        operator_guidance = args.operator_guidance_file.resolve().read_text().strip()
        if not operator_guidance:
            parser.error("--operator-guidance-file must contain non-empty text")
        role += (
            "\n\n# User-provided guidance for this episode\n\nThis text is an explicit user instruction for this fresh episode, not a prior\ntrajectory, demonstration or source of hidden state. Apply it only through\ncurrent-episode RGB, measured robot state and executed current-episode history.\nDo not infer any old object pose, outcome or action target from it.\n\n"
            + operator_guidance
            + "\n"
        )
    module_roots = [str(PROJECT_ROOT / "src"), *bindings.python_paths()]
    inherited = os.environ.get("PYTHONPATH")
    if inherited:
        module_roots.append(inherited)
    os.environ["PYTHONPATH"] = os.pathsep.join(module_roots)
    bindings.prepare_environment()
    token_limit = bindings.configuration().get("agent", {}).get("max_total_tokens")
    if token_limit is not None:
        if type(token_limit) is not int or token_limit < 0:
            parser.error("agent.max_total_tokens must be a nonnegative integer")
        os.environ["CODEX_MAX_TOTAL_TOKENS"] = str(token_limit)
    token_limit = int(os.environ.get("CODEX_MAX_TOTAL_TOKENS", "0"))
    if token_limit < 0:
        parser.error("CODEX_MAX_TOTAL_TOKENS must be nonnegative")
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    private = out / "private"
    private.mkdir(mode=448)
    jail = args.jail.resolve()
    runtime = build_jail(jail, Path(sys.executable), args.codex)
    public = jail / "episode"
    native = public / "rollout"
    credentials_inside = Path(
        os.environ.get(
            "CODEX_HOME", str(Path(os.environ.get("HOME", "/root")) / ".codex")
        )
    )
    credentials = jail / str(credentials_inside).lstrip("/")
    credentials.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.auth_file, credentials / "auth.json")
    (credentials / "auth.json").chmod(384)
    os.chown(credentials / "auth.json", 65534, 65534)
    os.chown(credentials, 65534, 65534)
    (credentials / "config.toml").write_text(
        "model = "
        + json.dumps(args.model)
        + '\nmodel_provider = "openai"\nmodel_reasoning_effort = '
        + json.dumps(args.effort)
        + '\ncli_auth_credentials_store = "file"\nweb_search = "disabled"\n'
    )
    os.chown(credentials / "config.toml", 65534, 65534)
    contexts = private / "prompt_source"
    skill = contexts / "hybrid-policy"
    (skill / "context").mkdir(parents=True)
    (skill / "SKILL.md").write_text(role)
    (skill / "context/teacher_context.md").write_text(
        "Use only current-episode permitted evidence. No prior task hints or successful examples.\n"
    )
    step_contract = "GPT chooses execution length within the remaining native horizon"
    (skill / "context/eef_control.md").write_text(
        "Configured dual-arm joint interface: six joints per arm. Own native EEF is world meters/wxyz. Opening command 0=closed,1=open. Explicit dual-arm bounded EEF targets, 0.05m/0.35rad maximum, "
        + step_contract
        + ". Guarded DLS from measured q, robot-only swept self-collision, synchronized TOPP, actual tracking/interruption feedback. No object geometry. Closing is not grasp proof. Inspect RGB after execution.\n"
    )
    if args.role_file is not None:
        from event_trigger.engine.policy_context import prepare as prepare_mode_context

        context_resources = prepare_mode_context(args.role_file, skill)
    else:
        context_resources = []
    with (skill / "context/eef_control.md").open("a") as stream:
        stream.write(
            "\nFrame semantics for the configured dual-arm embodiment:\n- current_eef and target both refer to native_eef in world coordinates. This is\n  the native get_arm_pose/get_ee_pose reference, not the gripper center.\n- The nominal robot gripper center (native TCP) is local [0.12, 0, 0] from that\n  reference: p_center = p_eef + R(quaternion_wxyz) @ [0.12, 0, 0]. Local +x is\n  forward along the tool; opposing fingers move along local +/-y. This fixed\n  robot geometry describes your own tool, never an object or a contact target.\n  Keep output targets in native_eef coordinates; IK already uses that reference.\n  Do not apply this 0.12 m twice or reinterpret target as a center command.\n- Quaternion is unit wxyz. Rotating the tool changes its closing plane and the\n  nominal center relative to the EEF. Current RGB supplies object relations;\n  no camera calibration, object pose, table height or contact oracle is given.\n- steps counts real native ACKs toward the SAME absolute target, not a Cartesian\n  delta repeated steps times and not a fixed 25 Hz duration. Native TOPP duration\n  varies. IK is recomputed after every ACK, while GPT sees new RGB at the end of\n  its chosen segment. Select when to observe again from clearance/uncertainty.\n- tracking_ok verifies measured robot tracking of the bounded joint command;\n  it does not prove final target arrival, contact, object stability or grasp.\n  Compare measured EEF to your target and inspect actual object-finger geometry.\n- gripper_opening_command is the last opening command, not measured finger gap.\n  Choose actuator-settle observation length yourself from actual RGB/ACK.\n"
        )

    def prepare_role(skill_root, name, role_text):
        agent = public / name
        agent.mkdir()
        (agent / "scratch").mkdir()
        shutil.copytree(skill_root / "context", agent / "context")
        (agent / "SKILL.md").write_text(role_text)
        from event_trigger.policy_agent.robodojo.skill.working_memory import NOTES_HEADER

        (agent / "NOTES.md").write_text(NOTES_HEADER)
        source = agent / "source"
        source.mkdir()
        from event_trigger.robot_references import copy_robot_references

        copy_robot_references(GPT_ROOT, source)
        write_json(
            agent / "workspace.json",
            dict(
                controller_output=str(native),
                python_executable=sys.executable,
                observations_path=str(native / "observations"),
                history_path=str(native / "original_policy_history.json"),
                notes_path=str(agent / "NOTES.md"),
                episode_experience_path=str(native / "experience/manifest.json"),
                supervisor_history_path=str(native / "history.json"),
                source_root=str(source),
                original_conversation_available=False,
                prior_episodes_available=False,
                role="hybrid-controller",
            ),
        )
        own_agent_workspace(agent)
        return agent

    def prepare(audit, skill_root, *, method):
        del audit, method
        return prepare_role(skill_root, "agent", role)

    def agent_config(audit, agent):
        del audit, agent
        from event_trigger.policy_agent.robodojo.skill.model_transport import (
            config as transport_config,
        )

        return dict(
            model=framework.MODEL,
            model_reasoning_effort=framework.EFFORT,
            sqlite_home=str(credentials_inside / "runtime_db"),
            log_dir=str(credentials_inside / "runtime_logs"),
            compact_prompt="Compact only this current simulation episode. Preserve the native instruction, current System05 subtask/index and completed-memory facts, controller ownership and takeover instance, protected results, current robot/gripper state, visually verified object relations, same-episode EEF-to-image calibration, failed hypotheses, the last executed physical action, and the next required verification. Preserve that raw RGB, actions, observations, NOTES.md, original_policy_history.json and experience/manifest.json remain available on disk and must be reread when needed. Do not introduce object coordinates, reward, hidden simulator state, another trajectory, or any fact not supported by the permitted current-episode evidence.",
            default_permissions="rollout_agent",
            **transport_config(args.auth_file),
            **{
                "features.shell_tool": True,
                "features.view_image": True,
                "features.shell_snapshot": False,
                "memories.use_memories": False,
                "memories.generate_memories": False,
                "permissions.rollout_agent.filesystem": {"/": "write"},
                "permissions.rollout_agent.network.enabled": True,
            },
        )

    framework.SKILL_ROOT = contexts / "skill"
    framework.prepare_workspace = prepare
    framework.agent_config = agent_config

    def configured_specs(method):
        specs = tool_specs(method)
        return specs

    framework.tool_specs = configured_specs
    framework.PROVIDER = "openai"
    environment = dict(os.environ)
    for key in (
        "CODEX_THREAD_ID",
        "CODEX_SESSION_ID",
        "CODEX_PERMISSION_PROFILE",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ROLLOUT_AUTH_PROFILE",
    ):
        environment.pop(key, None)

    def transport_factory(argv, workspace):

        def popen(command, **kw):
            # A resident host already has CUDA/provider threads. Perform chroot
            # and privilege changes only after exec in a fresh helper process.
            isolated = [
                sys.executable,
                "-B",
                "-m",
                "event_trigger.policy_agent.robot_control.isolation_exec",
                "--root",
                str(jail),
                "--cwd",
                str(public / "agent"),
                "--",
                *command,
            ]
            kw.update(env=environment, cwd=str(public / "agent"))
            return subprocess.Popen(isolated, **kw)

        class Isolated(StdioAppServer):
            def request(self, method, parameters, timeout):
                parameters = dict(parameters)
                if method == "thread/start":
                    parameters.pop("permissions", None)
                    parameters["sandbox"] = "danger-full-access"
                elif method in ("turn/start", "command/exec"):
                    parameters.pop("permissions", None)
                    parameters["sandboxPolicy"] = dict(
                        type="externalSandbox", networkAccess="enabled"
                    )
                return super().request(method, parameters, timeout)

        return Isolated(argv, workspace, popen=popen)

    worker = rollout = None

    def terminate(signum, frame):
        raise KeyboardInterrupt("User interrupted this owned episode")

    signal.signal(signal.SIGTERM, terminate)
    write_json(out / "isolation.json", runtime)
    write_json(
        out / "launch_manifest.json",
        dict(
            schema="hybrid.launch_manifest.v1",
            seed=args.seed,
            episode_index=args.episode_index,
            task=args.task,
            context_resources=context_resources,
            prior_episodes_available=False,
            role_file=str(args.role_file.resolve()),
            role_sha256=hashlib.sha256(role.encode()).hexdigest(),
            protocol_profile="interaction-mix",
            hybrid_direct=True,
            review_horizon=32,
            system0_execution_limit=32,
            approved_policy_limit=32,
            correction_limit=5,
            history_format="shared executed episode experience",
            robot_intent_scope="current candidate during System0 ownership",
            codex_context_policy="same_thread_committed_stage_working_memory",
            reset_policy="one episode initialization; no mid-episode reset",
            model=framework.MODEL,
            effort=framework.EFFORT,
            gpu_visibility=os.environ.get("CUDA_VISIBLE_DEVICES"),
            native_output=str(native),
        ),
    )
    write_json(
        out / "token_budget.json",
        dict(
            max_total_tokens=token_limit,
            accounting="Cumulative API input plus output; cached input counted within input",
            context_truncated_at_committed_stages=True,
            enforcement="Stop on reported cumulative usage before further dispatch",
        ),
    )
    try:
        policy_class = framework.CodexPolicy
        policy_options = {}
        worker = policy_class(
            private / "codex",
            str(args.codex),
            method="gpt_only",
            network_stall_timeout=180,
            transport_factory=transport_factory,
            **policy_options,
        )
        active_run = os.environ.get("EVENT_TRIGGER_ACTIVE_RUN")
        if active_run:
            from event_trigger.launcher.codex_accounting import CodexAccounting

            worker.accounting = CodexAccounting(
                active_run, credentials / "sessions", worker.thread_id
            )
        worker.image_max_edge = 0
        worker_metadata = json.loads((private / "codex/worker.json").read_text())
        worker_metadata["codex_image_max_edge"] = 0
        write_json(private / "codex/worker.json", worker_metadata)
        rollout = EpisodeTools(
            native,
            args.seed,
            args.episode_index,
            public / "agent/NOTES.md",
            task_name=args.task,
        )
        if active_run:
            from event_trigger.launcher.local_host import install_cancellation_guard

            install_cancellation_guard(rollout.session, active_run)
        worker.run(rollout)
        if rollout.result is not None:
            write_json(out / "result.json", rollout.result)
    except TokenBudgetExceeded as error:
        finish_token_budget(worker, rollout, out, error)
    except BaseException as error:
        if rollout is not None:
            try:
                rollout.session._flush_history()
            except Exception:
                traceback.print_exc()
        write_json(
            out / "failure.json",
            dict(
                error_type=type(error).__name__,
                error=str(error),
                step_id=0 if rollout is None else rollout.tick,
                classification="infrastructure_or_protocol_failure",
            ),
        )
        traceback.print_exc()
        if (
            rollout is not None
            and rollout.session.started
            and (not rollout.session.finished)
        ):
            try:
                write_json(
                    out / "result.json",
                    rollout.session._finish(
                        "host_exception_incomplete", early_stop=True
                    ),
                )
            except Exception:
                traceback.print_exc()
        raise
    finally:
        failure_in_flight = sys.exc_info()[0] is not None
        cleanup_errors = cleanup_episode(
            worker, rollout, native, out, public, credentials
        )
        if cleanup_errors and not failure_in_flight:
            raise RuntimeError("Episode cleanup failed: " + json.dumps(cleanup_errors))


if __name__ == "__main__":
    main()
