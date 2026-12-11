"""Phase-specific decisions bound to an immutable host observation.

The actor supplies judgments and commands. Identifiers, repeated explanations
and protocol-only fields are expanded here, never inferred from hidden state.
The execution engine remains the final authority for every action/transaction.
"""

from copy import deepcopy
import hashlib
import json
from ..io import ControllerContractError, InputError


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def obj(properties):
    return dict(
        type="object",
        properties=properties,
        required=list(properties),
        additionalProperties=False,
    )


def enum(*values):
    return dict(type="string", enum=list(values))


def shared_schema(schema):
    """Encode identical schema blocks once instead of once per control mode."""
    from collections import Counter

    counts = Counter()

    def count(node):
        if not isinstance(node, dict):
            return
        if (node.get("type") == "object" or "anyOf" in node) and len(
            json.dumps(node)
        ) > 180:
            counts[digest(node)] += 1
        for value in node.values():
            if isinstance(value, dict):
                for child in value.values():
                    count(child)
            elif isinstance(value, list):
                for child in value:
                    count(child)

    count(schema)
    definitions = {}

    def project(node, root=False):
        if isinstance(node, list):
            return [project(value) for value in node]
        if not isinstance(node, dict):
            return node
        key = digest(node)
        if not root and counts[key] > 1:
            name = "shape_" + key[:16]
            if name not in definitions:
                definitions[name] = project(node, root=True)
            return {"$ref": "#/$defs/" + name}
        return {k: project(v) for (k, v) in node.items()}

    result = project(schema, root=True)
    if definitions:
        result["$defs"] = definitions
    return result


STRING = dict(type="string", minLength=1)
ARMS = ("left", "right")
JUDGED = {"keep_system0", "approve", "edit", "takeover"}


def appended_occurrences(packet, mode):
    if mode not in ("accept_transition", "accept_policy_transition") or not packet.get(
        "pending_transition"
    ):
        return None
    state = packet.get("system05") or {}
    previous, stage = (
        state.get("approved_completed_subtasks"),
        state.get("current_subtask"),
    )
    if (
        isinstance(previous, list)
        and len(previous) == state.get("committed_idx")
        and isinstance(stage, str)
        and stage.strip()
        and all(isinstance(value, str) and value.strip() for value in previous)
    ):
        return [*previous, stage]
    return None


class DecisionTicket:
    def __init__(self, packet, specs):
        self.packet = deepcopy(packet)
        self.identity = digest(packet)
        self.executed = False
        self.response_schema = next(
            (
                s["inputSchema"]["properties"]["response"]
                for s in specs
                if s["name"] == "robodojo_act"
            )
        )
        self.branches = {
            mode: self._branch(mode) for mode in packet["allowed_decisions"]
        }
        for mode, branch in self.branches.items():
            if mode in (
                "accept_transition",
                "accept_policy_transition",
                "handoff",
                "correct_successor",
                "complete_subtask",
            ):
                branch["properties"]["carry_forward"] = dict(
                    type="string",
                    minLength=1,
                    description="Optional compact cross-stage working state in this same decision: "
                    "preserved object relations, reusable EEF/image estimates with frame/uncertainty, "
                    "unresolved issues and useful evidence paths. Update prior carry-forward facts; "
                    "do not repeat raw action history or turn predicted effects into facts. "
                    "Host keeps ordered stages, provenance, evidence references and initial RGB. "
                    "Do not duplicate that ledger or ACK inventory here. Preserve useful prior working facts.",
                )
        # Structured output requires every declared property to be required.
        # Represent an optional combined outcome as two complete alternatives;
        # the local binding contract still permits either form for that mode.
        strict_branches = []
        for mode, branch in self.branches.items():
            branch = deepcopy(branch)
            if "final_policy_stage" in branch["properties"]:
                branch["required"].append("final_policy_stage")
            if appended_occurrences(self.packet, mode) is not None:
                branch["properties"]["completed"] = dict(
                    anyOf=[enum("append_current"), branch["properties"]["completed"]]
                )
            variants = []
            if mode == "repair_semantics" and "current_subtask" in branch["properties"]:
                retarget = deepcopy(branch)
                retarget["required"].append("current_subtask")
                if "press_arms" not in retarget["required"]:
                    retarget["required"].append("press_arms")
                variants.append(retarget)
                branch["properties"].pop("current_subtask")
                if "press_arms" not in branch["required"]:
                    branch["properties"].pop("press_arms", None)
                    branch["properties"].pop("press_preparation_arms", None)
                    branch["properties"].pop("loading_directions", None)
            variants.append(branch)
            for optional in (
                "interaction_outcome",
                "press_retreat",
                "after_press_successor",
                "rejected_successor_id",
                "press_preparation_arms",
                "loading_directions",
                "until_target",
                "transport_waypoints",
                "release_at_target",
                "carry_forward",
            ):
                expanded = []
                for variant in variants:
                    if optional in variant["properties"]:
                        supplied = deepcopy(variant)
                        supplied["required"].append(optional)
                        if optional == "interaction_outcome":
                            supplied["properties"]["assessment"]["properties"][
                                "execution_status"
                            ] = enum("progressing", "recovered")
                        expanded.append(supplied)
                        variant["properties"].pop(optional)
                        if optional == "until_target":
                            variant["properties"]["steps"]["maximum"] = min(
                                5, variant["properties"]["steps"]["maximum"]
                            )
                    expanded.append(variant)
                variants = expanded
            strict_branches.extend(
                v
                for v in variants
                if not (
                    (
                        "transport_waypoints" in v["properties"]
                        or "release_at_target" in v["properties"]
                    )
                    and "until_target" not in v["properties"]
                )
                and not (
                    mode in ("approve", "edit", "eef")
                    and "rejected_successor_id" in v["properties"]
                    and "interaction_outcome" not in v["properties"]
                )
            )
        from .compact_assessment import (
            current_stage,
            grasp_handback_form,
            motion_verdict_allowed,
            offered,
            prefix_form,
            schema as compact_schema,
        )

        # Prefer the short ordinary approval form. The full form remains valid
        # for legacy actors; correction and completion contracts stay full.
        compact_branches = []
        self.grasp_handback = grasp_handback_form(
            self.packet, self.branches.get("keep_system0")
        )
        if self.grasp_handback:
            compact_branches.append(self.grasp_handback)
        for branch in strict_branches:
            fields = branch["properties"]
            mode = fields["mode"]["enum"][0]
            if "assessment" in fields and offered(self.packet, mode, fields):
                motion = {
                    key: value
                    for key, value in fields.items()
                    if key not in ("assessment", "reason")
                }
                if motion_verdict_allowed(self.packet, mode, motion):
                    compact_branches.append(obj(motion))
                compact = deepcopy(branch)
                compact["properties"]["assessment"] = compact_schema(
                    fields["assessment"]
                )
                if mode == "eef":
                    compact["properties"]["press_low_decision"]["enum"] = ["deepen"]
                if current_stage(self.packet):
                    short = prefix_form(compact)
                    if mode == "eef":
                        short["properties"]["assessment"]["description"] = (
                            "Current low-point correction: give the visible depth cue and next motion once. "
                            "The current subtask and reason are supplied from this ticket and intent evidence."
                        )
                    compact_branches.append(short)
                compact_branches.append(compact)
        self.schema = shared_schema(
            obj(dict(decision=dict(anyOf=compact_branches + strict_branches)))
        )
        from .output_schema import validate_output_schema

        validate_output_schema(self.schema)

    def _branch(self, mode):
        properties = dict(mode=enum(mode), reason=STRING)
        if mode == "takeover":
            # Reuse the existing reason field; the unchanged assessment contains
            # the actual evidence. No extra explanatory field or model turn.
            from event_trigger.engine.direct_escalation import REPEATED, LIMIT, SUSTAINED

            properties["reason"] = enum(REPEATED, LIMIT, SUSTAINED)
        if mode == "resume_system0":
            properties["trajectory_recovered"] = dict(type="boolean", enum=[True])
            properties["safe_system0_entry"] = dict(type="boolean", enum=[True])
            properties["requirements"] = dict(
                type="array",
                minItems=1,
                items=obj(
                    dict(
                        description=STRING, satisfied=dict(type="boolean", enum=[True])
                    )
                ),
            )
        if mode == "correct_successor":
            properties["current_subtask"] = STRING
        from event_trigger.interaction_intent import (
            PRESS_ARMS_SCHEMA,
            PRESS_PREPARATION_ARMS_SCHEMA,
            LOADING_DIRECTIONS_SCHEMA,
            press_actuation_schema,
            press_action_schema,
            press_outcome_arms,
            requests_press_intent,
        )

        if requests_press_intent(self.packet, mode):
            if self.packet.get("finish_routing"):
                from event_trigger.interaction_intent import FINAL_STAGE_SCHEMA

                properties["final_policy_stage"] = deepcopy(FINAL_STAGE_SCHEMA)
            properties["press_arms"] = deepcopy(PRESS_ARMS_SCHEMA)
        source = self.response_schema["properties"]
        mixed = self.packet.get("mixed_control")
        from event_trigger.engine.press_continuation import offered

        routine = mode == "keep_system0" and offered(self.packet)
        prefix_handback = mode == "keep_system0" and bool(mixed) and not routine
        combined = bool(mixed) and (
            mode in ("accept_transition", "verify_completion")
            or mode == "complete_subtask"
            and self.packet["step_id"] > mixed["entry_step_id"]
        )
        trusted = mode == "accept_policy_transition"
        if (
            trusted
            or combined
            or mode in JUDGED
            or (mode == "eef" and self.packet["owner"] == "system0")
        ) and not self.packet.get("initial_goal_review"):
            properties["assessment"] = deepcopy(source["assessment"])
            statuses = properties["assessment"]["properties"]["execution_status"][
                "enum"
            ]
            properties["assessment"]["properties"]["execution_status"]["enum"] = (
                ["not_started"]
                if self.packet["step_id"] == 0
                else [status for status in statuses if status != "not_started"]
            )
            if routine:
                properties["assessment"]["properties"]["execution_status"] = enum(
                    "progressing", "uncertain", "failed"
                )
            if mode == "approve" or prefix_handback or routine:
                properties["assessment"]["properties"]["intent_status"] = enum(
                    "aligned"
                )
            if prefix_handback or combined:
                properties["assessment"]["properties"]["execution_status"] = enum(
                    "progressing", "recovered"
                )
            if trusted:
                properties["assessment"]["properties"]["execution_status"] = enum(
                    "uncertain"
                )
                properties["assessment"]["properties"]["intent_status"] = enum(
                    "aligned"
                )
        release_arms = [
            arm
            for arm, goal in (self.packet.get("mixed_control") or {})
            .get("goals", {})
            .items()
            if goal == "release"
        ]
        acquire_arms = [
            arm
            for arm, goal in (self.packet.get("mixed_control") or {})
            .get("goals", {})
            .items()
            if goal == "acquire"
        ]
        press_arms = sorted(press_outcome_arms(mixed))
        press_receipt = (
            press_actuation_schema(mixed["entry_step_id"] + 1, self.packet["step_id"])
            if press_arms
            else None
        )
        if (press_arms or "press_review" in self.packet) and mode in (
            "approve",
            "edit",
            "eef",
        ):
            from event_trigger.engine.press_policy_continuation import eligible

            properties["press_actions"] = press_action_schema(
                self.packet.get("press_review"),
                policy_continuation=mode == "approve" and eligible(self.packet),
            )
        cached = (self.packet.get("press_review") or {}).get("confirmed_press")
        from event_trigger.interaction_intent import reusable_press_receipt

        if (
            (prefix_handback or combined)
            and press_arms
            and not reusable_press_receipt(mixed, cached, mode)
        ):
            properties["press_actuation_steps"] = press_receipt
        if (self.packet.get("press_review") or {}).get("low_point") and mode in (
            "approve",
            "edit",
            "eef",
        ):
            from event_trigger.engine.press_lowpoint import schema as low_schema

            properties["press_low_decision"] = low_schema()
            properties["press_low_decision"]["enum"] = (
                ["deepen", "visual_confirmed", "preparation"]
                if mode == "eef"
                else ["visual_confirmed", "policy_continue", "preparation"]
                if mode == "approve"
                else ["visual_confirmed", "preparation"]
            )
        if (mode == "keep_system0" or combined) and acquire_arms:
            properties["acquired_arms"] = dict(
                type="array", maxItems=len(acquire_arms), items=enum(*acquire_arms)
            )
        if (mode == "keep_system0" or combined) and release_arms:
            eligible = self.packet["mixed_control"]["release_handback_options"]
            properties["release_outcomes"] = obj(
                {arm: enum(*eligible[arm]) for arm in release_arms}
            )
        if mode in ("approve", "edit", "eef") or prefix_handback:
            direct = mode == "eef" and self.packet["owner"] == "gpt"
            maximum = min(
                32 if mode == "approve" or prefix_handback or direct else 5,
                self.packet.get("remaining_steps", 32),
            )
            if self.packet["owner"] == "system0":
                proposal = self.packet.get("system0_proposal") or {}
                contract = self.packet.get("prefix_review_contract") or {}
                maximum = min(
                    maximum,
                    proposal.get("execution_limit", maximum),
                    contract.get("maximum_steps", maximum),
                )
                mixed = self.packet.get("mixed_control")
                if mixed and (mode == "approve" or prefix_handback):
                    maximum = min(maximum, mixed.get("policy_execution_limit", 32))
            if mode == "eef":
                maximum = min(maximum, self.packet.get("eef_execution_limit", maximum))
            if mode in ("edit", "eef"):
                maximum = min(
                    maximum,
                    (self.packet.get("finish_routing") or {}).get(
                        "correction_budget", maximum
                    ),
                )
            properties["steps"] = dict(type="integer", minimum=1, maximum=maximum)
            if mode == "approve" and (self.packet.get("press_review") or {}).get(
                "withdrawal_prefix"
            ):
                properties["steps"]["description"] = (
                    "For the exact press_actions in press_review.withdrawal_prefix, use its maximum_steps "
                    "(0 means no valid withdrawal prefix). Other phases retain their own motion checks."
                )
        if mode in ("eef",):
            properties["target"] = deepcopy(source["target"])
        if mode == "withdraw_completion":
            properties["requirements"] = dict(
                type="array",
                minItems=1,
                description="Current-goal requirements that remain unmet; withdraw the completion claim without advancing memory or changing ownership.",
                items=obj(
                    dict(
                        description=STRING, satisfied=dict(type="boolean", enum=[False])
                    )
                ),
            )
        if mode in ("edit",):
            properties["edit"] = deepcopy(source["edit"])
        if mode in (
            "complete_subtask",
            "return_initial_joints",
            "accept_transition",
            "verify_completion",
        ):
            properties["entire_subtask_complete"] = dict(type="boolean")
            properties["requirements"] = dict(
                type="array",
                minItems=1,
                items=obj(dict(description=STRING, satisfied=dict(type="boolean"))),
            )
        if mode == "verify_completion":
            properties["entire_task_complete"] = dict(type="boolean")
        if mode in (
            "complete_subtask",
            "repair_semantics",
            "accept_transition",
            "accept_policy_transition",
            "verify_completion",
        ):
            properties["completed"] = dict(type="array", items=STRING)
            if trusted:
                properties["completed"]["description"] = (
                    "Ordered prior occurrences plus the current stage, accepted by policy trust. This is not a verified physical-success list."
                )
        if mode == "repair_semantics":
            count = self.packet["system05"]["committed_idx"]
            properties["completed"].update(
                minItems=count,
                maxItems=count,
                description="Correct only previous completed occurrences in order, preserving repeated labels. "
                "Keep exactly this many entries; complete_subtask appends the current stage.",
            )
        if mode == "stop":
            failure = self.packet.get("failure_contract") or {}
            conditions = [r["id"] for r in failure.get("irreversible_conditions", [])]
            if not conditions:
                raise ControllerContractError(
                    "Host advertised stop without an explicit failure contract"
                )
            properties["stop_condition"] = enum(*conditions)
            properties["stop_observation_steps"] = dict(
                type="array",
                items=dict(type="integer", enum=[self.packet["step_id"]]),
                minItems=1,
                maxItems=1,
                description="Configured irreversible outcome: cite the current actual observation.",
            )
        branch = obj(properties)
        if "final_policy_stage" in properties:
            # Native archived decisions predate stage routing. Structured live actors always classify.
            branch["required"].remove("final_policy_stage")
        if "press_arms" in properties:
            branch["properties"]["press_preparation_arms"] = deepcopy(
                PRESS_PREPARATION_ARMS_SCHEMA
            )
            branch["properties"]["loading_directions"] = deepcopy(
                LOADING_DIRECTIONS_SCHEMA
            )
        if mode == "eef" and (press_arms or "press_review" in self.packet):
            from event_trigger.engine.press_recovery import eligible as retreat_eligible, schema

            if retreat_eligible(self.packet["owner"], self.packet.get("mixed_control")):
                branch["properties"]["press_retreat"] = schema()
        low = (self.packet.get("press_review") or {}).get("low_point")
        if low and mode in ("approve", "edit", "eef"):
            proposal = self.packet.get("pending_transition") or {}
            if low.get("after_motion_successor_id") == proposal.get(
                "proposal_id"
            ) and proposal.get("proposal_id"):
                from event_trigger.engine.press_transaction import schema as after_schema

                branch["properties"]["after_press_successor"] = after_schema(
                    proposal["proposal_id"],
                    classify=bool(self.packet.get("finish_routing")),
                )
            if mode == "eef":
                choices = [
                    branch["properties"]["target"],
                    obj(
                        dict(down_m=dict(type="number", minimum=0.000001, maximum=0.05))
                    ),
                ]
                if low.get("loading_plan"):
                    choices.append(
                        obj(dict(continue_loading=enum(low["loading_plan"]["plan_id"])))
                    )
                branch["properties"]["target"] = dict(
                    anyOf=choices,
                    description="Full dual-arm target, or explicit down_m for current loaded arms; "
                    "continue_loading preserves the original target and attainment tolerance.",
                )
        if mode == "complete_subtask" and self.packet.get("pending_transition"):
            branch["properties"]["rejected_successor_id"] = enum(
                self.packet["pending_transition"]["proposal_id"]
            )
        if mode == "repair_semantics":
            from event_trigger.engine.successor_transactions import can_retarget_current

            if can_retarget_current(self.packet):
                branch["properties"]["current_subtask"] = dict(
                    STRING,
                    description="Optional explicit replacement for a wrong active goal; preserve completed memory.",
                )
                branch["properties"].setdefault(
                    "press_arms", deepcopy(PRESS_ARMS_SCHEMA)
                )
                branch["properties"]["press_preparation_arms"] = deepcopy(
                    PRESS_PREPARATION_ARMS_SCHEMA
                )
                branch["properties"]["loading_directions"] = deepcopy(
                    LOADING_DIRECTIONS_SCHEMA
                )
        if (
            mixed
            and mode in ("approve", "edit", "eef")
            and "keep_system0" in self.packet["allowed_decisions"]
        ):
            outcome = {}
            if acquire_arms:
                outcome["acquired_arms"] = dict(
                    type="array", maxItems=len(acquire_arms), items=enum(*acquire_arms)
                )
            if release_arms:
                eligible = mixed["release_handback_options"]
                outcome["release_outcomes"] = obj(
                    {arm: enum(*eligible[arm]) for arm in release_arms}
                )
            if press_arms:
                outcome["press_actuation_steps"] = deepcopy(press_receipt)
            if self.packet.get("pending_transition"):
                branch["properties"]["rejected_successor_id"] = dict(
                    enum(self.packet["pending_transition"]["proposal_id"]),
                    description="Explicitly reject this premature successor for this action; retain the current stage and execute the selected continuation.",
                )
            branch["properties"]["interaction_outcome"] = obj(outcome)
            branch["properties"]["interaction_outcome"]["description"] = (
                "Optional: confirm the previous interaction from actual execution_evidence, "
                "then perform this next action in the same decision. Does not claim future success."
            )
        if mode == "eef" and self.packet["owner"] == "gpt":
            from event_trigger.engine.direct_release import schema as release_schema

            branch["properties"]["release_at_target"] = release_schema()
            branch["properties"]["until_target"] = dict(
                type="boolean",
                enum=[True],
                description="Optional: steps becomes a 1..32-ACK budget toward this fixed target. Stop on measured arrival or execution failure; no task-success inference. Without it, 1..5 exact ACKs.",
            )
            branch["properties"]["transport_waypoints"] = dict(
                type="array",
                minItems=1,
                maxItems=7,
                items=deepcopy(source["target"]),
                description="Optional with until_target=true: explicit pose waypoints after target share the same ACK budget. Each leg <=5cm/0.35rad; preserve both gripper commands. Use a justified clear route, ending before a decision needing new visual evidence.",
            )
        return branch

    def bind(self, decision, current):
        if self.executed or digest(current) != self.identity:
            raise InputError(
                "Decision ticket already consumed or current evidence changed; no execution"
            )
        if not isinstance(decision, dict) or decision.get("mode") not in self.branches:
            raise InputError("Select one current allowed decision")
        mode = decision["mode"]
        schema = self.branches[mode]
        from .compact_assessment import (
            bind_grasp_handback,
            bind_motion_verdict,
            expand_prefix,
            is_compact,
            motion_verdict_allowed,
            offered,
            schema as compact_schema,
        )

        grasp_verdict = "grasp_cue" in decision
        if grasp_verdict:
            if not self.grasp_handback:
                raise InputError("No grasp handback is offered on this ticket")
            validate_shape(decision, self.grasp_handback)
            decision = bind_grasp_handback(self.packet, decision)
        elif "assessment" in schema["properties"] and motion_verdict_allowed(
            self.packet, mode, decision
        ):
            decision = bind_motion_verdict(self.packet, decision)
        decision = expand_prefix(self.packet, decision)
        if decision.get("completed") == "append_current":
            occurrences = appended_occurrences(self.packet, mode)
            if occurrences is None:
                raise InputError(
                    "No ordered history and current successor bound to this ticket"
                )
            decision = dict(decision, completed=occurrences)
        if is_compact(decision.get("assessment")):
            if "assessment" not in schema["properties"] or not (
                grasp_verdict or offered(self.packet, mode, decision)
            ):
                raise InputError(
                    "Compact assessment is only for ordinary policy approval"
                )
            schema = deepcopy(schema)
            schema["properties"]["assessment"] = compact_schema(
                schema["properties"]["assessment"]
            )
        choice = decision.get("after_press_successor")
        if (
            self.packet.get("finish_routing")
            and isinstance(choice, dict)
            and "final_policy_stage" not in choice
        ):
            decision = dict(
                decision, after_press_successor=dict(choice, final_policy_stage=False)
            )
        validate_shape(decision, schema)
        if mode == "eef" and self.packet["owner"] == "gpt":
            from event_trigger.engine.direct_step_limit import validate_steps

            try:
                validate_steps(
                    decision.get("steps"),
                    self.packet["remaining_steps"],
                    decision.get("until_target", False),
                )
                if (
                    "transport_waypoints" in decision or "release_at_target" in decision
                ) and decision.get("until_target") is not True:
                    raise ValueError("Transport waypoints require until_target=true")
            except ValueError as error:
                raise InputError(str(error)) from error
        if decision.get("interaction_outcome") is not None and (
            decision.get("assessment") or {}
        ).get("execution_status") not in ("progressing", "recovered"):
            raise InputError(
                "interaction_outcome requires progressing or recovered observed execution; omit it for failed or uncertain continuation"
            )
        response = deepcopy(decision)
        # Working memory does not authorize motion or commit semantic state.
        response.pop("carry_forward", None)
        response["request_id"] = self.packet["request_id"]
        response["evidence"] = dict(
            reason=response["reason"],
            observation_paths=[self.packet["observation_path"]],
            instance_id=self.packet["system05"]["instance_id"],
        )
        if "final_policy_stage" in response:
            response["evidence"]["final_policy_stage"] = response.pop(
                "final_policy_stage"
            )
        if mode == "accept_policy_transition":
            from event_trigger.engine.press_policy_trust import MARKERS

            response["evidence"].update(MARKERS)
        for key in (
            "trajectory_recovered",
            "safe_system0_entry",
            "support",
            "entire_subtask_complete",
            "entire_task_complete",
            "requirements",
            "stop_condition",
            "stop_observation_steps",
        ):
            if key in response:
                response["evidence"][key] = response.pop(key)
        proposal = self.packet.get("system0_proposal") or {}
        if (
            mode in JUDGED or (mode == "eef" and self.packet["owner"] == "system0")
        ) and not self.packet.get("initial_goal_review"):
            if (
                not isinstance(proposal.get("proposal_id"), str)
                or not proposal["proposal_id"]
            ):
                raise ControllerContractError(
                    "Host action review is missing the exact current System0 candidate"
                )
            response["proposal_id"] = proposal["proposal_id"]
        if mode == "repair_semantics":
            response["advance"] = False
        if mode == "withdraw_completion":
            response["evidence"]["entire_subtask_complete"] = False
        if mode in ("handoff", "correct_successor", "withdraw_completion"):
            response["proposal_id"] = self.packet["successor_after_completion"][
                "proposal"
            ]["proposal_id"]
        if mode in (
            "accept_transition",
            "accept_policy_transition",
            "verify_completion",
        ):
            successor = self.packet.get("successor_after_completion")
            semantic = (
                successor["proposal"]
                if successor
                else self.packet["pending_transition"]
            )
            response["proposal_id"] = semantic["proposal_id"]
        return response


def validate_shape(value, schema, _root=None):
    """Reject schema drift before touching the simulator, without coercion."""
    root = schema if _root is None else _root
    if "$ref" in schema:
        path = schema["$ref"].split("/")
        if path[:2] != ["#", "$defs"] or len(path) != 3:
            raise InputError("Unsupported decision schema reference")
        return validate_shape(value, root["$defs"][path[2]], root)
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                validate_shape(value, branch, root)
                return
            except InputError:
                pass
        raise InputError("Decision does not match a current schema branch")
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    actual = (
        "null"
        if value is None
        else "boolean"
        if type(value) is bool
        else "integer"
        if type(value) is int
        else "number"
        if type(value) is float
        else "string"
        if isinstance(value, str)
        else "array"
        if isinstance(value, list)
        else "object"
        if isinstance(value, dict)
        else "invalid"
    )
    if (
        kind
        and actual not in kinds
        and (not (actual == "integer" and "number" in kinds))
    ):
        raise InputError("Invalid decision field type; expected " + str(kind))
    if "enum" in schema and value not in schema["enum"]:
        raise InputError("Invalid decision enum; expected " + repr(schema["enum"]))
    if actual == "object":
        props = schema.get("properties", {})
        if set(schema.get("required", [])) - value.keys() or (
            schema.get("additionalProperties") is False and value.keys() - props.keys()
        ):
            raise InputError("Decision fields must match the current phase schema")
        for key, item in value.items():
            if key in props:
                validate_shape(item, props[key], root)
    elif actual == "array":
        if (
            not schema.get("minItems", 0)
            <= len(value)
            <= schema.get("maxItems", float("inf"))
        ):
            raise InputError("Invalid decision array length")
        for item in value:
            validate_shape(item, schema.get("items", {}), root)
    elif actual in ("integer", "number"):
        import math

        if not math.isfinite(value) or not schema.get(
            "minimum", -float("inf")
        ) <= value <= schema.get("maximum", float("inf")):
            raise InputError("Decision number outside schema bounds")
    elif actual == "string" and len(value.strip()) < schema.get("minLength", 0):
        raise InputError("Decision requires a nonempty explanation")
