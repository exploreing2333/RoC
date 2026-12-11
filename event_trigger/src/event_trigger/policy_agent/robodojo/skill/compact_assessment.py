"""A shorter ordinary approval judgment; omitted progress is never invented."""

from copy import deepcopy
from ..robodojo_server.gate_assessment import COMPACT_FIELDS as FIELDS, is_compact

PREFIX_FIELDS = tuple(key for key in FIELDS if key != "current_subgoal")

# Native action annotations may accompany a motion verdict. Contact outcomes,
# handback, loading verification and semantic claims each have separate forms.
MOTION_FIELDS = frozenset(
    (
        "mode",
        "steps",
        "press_arms",
        "press_preparation_arms",
        "loading_directions",
        "press_actions",
    )
)


def motion_verdict_allowed(packet, mode, fields):
    return (
        packet.get("owner") == "system0"
        and current_stage(packet)
        and mode in ("approve", "keep_system0")
        and offered(packet, mode, fields)
        and set(fields) <= MOTION_FIELDS
    )


def bind_motion_verdict(packet, decision):
    # The actor selected this exact candidate. Its selection says nothing
    # about a preceding object effect. Record that distinction for old callers.
    intent = "Actor approved this candidate for the current subtask."
    return dict(
        decision,
        reason=intent,
        assessment=dict(
            current_subgoal=current_stage(packet),
            execution_status="not_started" if packet["step_id"] == 0 else "uncertain",
            execution_evidence="No prior effect asserted by this motion verdict.",
            intent_status="aligned",
            intent_evidence=intent,
        ),
    )


def grasp_handback_form(packet, branch):
    """A current-frame grasp judgment can carry the observed effect and return ownership together."""
    mixed = packet.get("mixed_control") or {}
    goals = mixed.get("goals") or {}
    fields = ("mode", "steps", "acquired_arms")
    if (
        not branch
        or not current_stage(packet)
        or packet.get("owner") != "system0"
        or set(goals.values()) != {"acquire"}
        or mixed.get("entry_step_id") is None
        or packet["step_id"] <= mixed["entry_step_id"]
        or not set(fields) <= set(branch["required"])
        or set(branch["required"]) - {*fields, "reason", "assessment"}
    ):
        return None
    properties = {k: deepcopy(branch["properties"][k]) for k in fields}
    properties["acquired_arms"]["minItems"] = 1
    properties["grasp_cue"] = dict(
        type="string",
        minLength=1,
        description="Current visible evidence that the named arm(s) hold the object and policy can continue.",
    )
    return dict(
        type="object",
        properties=properties,
        required=list(properties),
        additionalProperties=False,
    )


def bind_grasp_handback(packet, decision):
    # All outcome information here comes from the actor's explicit observed
    # grasp. Native handback still checks the arm, gripper and proposed prefix.
    command = dict(decision)
    cue = command.pop("grasp_cue")
    return dict(
        command,
        reason=cue,
        assessment=dict(
            current_subgoal=current_stage(packet),
            execution_status="progressing",
            execution_evidence=cue,
            intent_status="aligned",
            intent_evidence="Actor returned control to the current policy candidate.",
        ),
    )


def current_stage(packet):
    stage = (packet.get("system05") or {}).get("current_subtask")
    return stage if isinstance(stage, str) and stage.strip() else None


def prefix_form(compact):
    """An ordinary exact-prefix decision can reuse its stated intent evidence as its reason."""
    result = deepcopy(compact)
    del result["properties"]["reason"]
    result["required"].remove("reason")
    assessment = result["properties"]["assessment"]
    del assessment["properties"]["current_subgoal"]
    assessment["required"] = list(PREFIX_FIELDS)
    assessment["description"] = (
        "Exact prefix: give observed status/evidence and candidate intent status/evidence. The ticket supplies the committed stage and reuses intent_evidence as the reason."
    )
    return result


def expand_prefix(packet, decision):
    assessment = decision.get("assessment")
    stage = current_stage(packet)
    mode = decision.get("mode")
    if (
        "reason" not in decision
        and stage
        and isinstance(assessment, dict)
        and set(assessment) == set(PREFIX_FIELDS)
        and offered(packet, mode, decision)
    ):
        return dict(
            decision,
            reason=assessment["intent_evidence"],
            assessment=dict(assessment, current_subgoal=stage),
        )
    return decision


def offered(packet, mode, properties):
    # A motion-only correction at the observed loaded point has the same
    # concise evidence needs as an exact prefix. Outcome claims stay separate.
    if mode == "eef":
        choice = properties.get("press_low_decision")
        deepen = (
            "deepen" in choice.get("enum", ())
            if isinstance(choice, dict)
            else choice == "deepen"
        )
        low = (packet.get("press_review") or {}).get("low_point") or {}
        if "after_press_successor" in properties:
            # The strict ticket binds the actual proposal ID, the actor's own
            # reason and the remaining-requirements declaration separately.
            if not low.get("after_motion_successor_id"):
                return False
        return bool(
            packet.get("owner") == "system0"
            and low
            and deepen
            and "interaction_outcome" not in properties
        )
    from event_trigger.engine.press_continuation import offered as routine_press

    return (
        mode == "approve"
        or mode == "keep_system0"
        and (not packet.get("mixed_control") or routine_press(packet))
    ) and not any(
        key in properties for key in ("interaction_outcome", "after_press_successor")
    )


def schema(full):
    result = deepcopy(full)
    result["properties"] = {key: result["properties"][key] for key in FIELDS}
    result["required"] = list(FIELDS)
    result["description"] = (
        "Ordinary approval: state the observed outcome once and the "
        "candidate suitability once. intent_evidence names the decisive candidate motion "
        "and which remaining physical requirement it advances. Target overlap alone is insufficient. "
        "No repeated task checklist or separate intent essays."
    )
    return result
