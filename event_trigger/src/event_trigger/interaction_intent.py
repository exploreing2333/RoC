"""Small operation metadata supplied within an existing event decision."""

PRESS_ARMS_SCHEMA = dict(
    type="array",
    maxItems=2,
    items=dict(type="string", enum=["left", "right"]),
    description="Arms intentionally pressing in the CURRENT stage, except accept_transition, "
    "accept_policy_transition, handoff and correct_successor describe the NEW successor arms. "
    "Do not carry the previous pressing arm into a successor using the other hand. "
    "Empty for grasping, placing, transport or mere downward motion.",
)

PRESS_PREPARATION_ARMS_SCHEMA = dict(
    type="array",
    maxItems=2,
    items=dict(type="string", enum=["left", "right"]),
    description="Optional current-operation intent: arms whose closing only prepares a press, "
    "not acquisition. Defaults to press_arms; [] keeps acquisition cues on both arms. "
    "May include a preparing nonpressing arm. Does not suppress held-object release "
    "and expires with the stage. Exclude an arm also acquiring in this stage. "
    "Describe the successor when press_arms does.",
)

LOADING_DIRECTIONS_SCHEMA = dict(
    anyOf=[
        dict(
            type="object",
            properties={
                arm: dict(
                    type="array", minItems=3, maxItems=3, items=dict(type="number")
                )
                for arm in arms
            },
            required=list(arms),
            additionalProperties=False,
        )
        for arms in (("left",), ("right",), ("left", "right"))
    ],
    description="Optional world unit loading vectors for the reviewed interaction, bound to its occurrence. "
    "Only with press_arms; omitted means retain current directions, or legacy [0,0,-1] for a new occurrence. "
    "Declare a nonvertical direction before executing the interaction. This describes motion, not success. "
    "Successor decisions describe the new occurrence. Keep the direction once this declared occurrence executes.",
)


def press_actuation_schema(minimum=1, maximum=None):
    """Nonempty actual-arm receipts, with every strict-output property required."""
    ack = dict(type="integer", minimum=minimum)
    if maximum is not None:
        ack["maximum"] = maximum
    return dict(
        anyOf=[
            dict(
                type="object",
                properties={arm: dict(ack) for arm in arms},
                required=list(arms),
                additionalProperties=False,
            )
            for arms in (("left",), ("right",), ("left", "right"))
        ],
        description="Actual acting arm -> effect ACK, followed by actual retreat. "
        "Use the arm visible in history, even if an earlier press_arms "
        "intent named another. Judge the visible target response over the actual loading interval relative to support; "
        "contact onset alone does not finish an unfinished loading motion. "
        "Use observed target/contact motion, not a pixel threshold, native scoring threshold or "
        "invented flush/end-stop position. Rebound is optional supporting evidence. "
        "Tool motion and ETG alone do not prove actuation. Describe the effect once in "
        "assessment.execution_evidence; uncertainty is not observed failure.",
    )


PRESS_ACTUATION_SCHEMA = press_actuation_schema()


def press_action_schema(review=None, policy_continuation=False):
    states = (review or {}).get("states", {})
    unresolved = any(state == "unloaded" for state in states.values())

    def values(arm):
        if review is None:
            return ["load", "unload", "inspect", "retry_failed"]
        if states.get(arm) == "loading" or not unresolved:
            return ["load", "unload", "inspect"]
        return (["load"] if policy_continuation else []) + [
            "unload",
            "inspect",
            "retry_failed",
        ]

    return dict(
        anyOf=[
            dict(type="null"),
            *[
                dict(
                    type="object",
                    properties={
                        arm: dict(type="string", enum=values(arm)) for arm in arms
                    },
                    required=list(arms),
                    additionalProperties=False,
                )
                for arms in (("left",), ("right",), ("left", "right"))
            ],
        ],
        description="Actual arm: load may finish loading then withdraw; unload has no substantial residual loading; "
        "inspect reveals the effect. retry_failed needs observed failure after withdrawal, never uncertainty. "
        "Null for preparation. Give evidence once in assessment/reason; intent proves no effect."
        + (
            " After retreat, load may approve an aligned exact policy prefix with "
            "execution_status=uncertain; the old effect remains unverified."
            if policy_continuation
            else ""
        ),
    )


def press_outcome_arms(scope):
    scope = scope or {}
    return {
        arm for arm, goal in scope.get("goals", {}).items() if goal == "press"
    } | set(scope.get("press_motion", {}))


FINAL_STAGE_SCHEMA = dict(
    type="boolean",
    description=(
        "Does this stage perform the last physical operation in the overall instruction? "
        "For a handoff classify the successor. True allows corrections and returns the finishing motion to the original policy."
    ),
)


def reusable_press_receipt(scope, receipt, mode=None):
    """Shared coverage check for an already occurrence-bound effect receipt."""
    return bool(
        receipt
        and receipt.get("retreated")
        and not (
            mode in ("complete_subtask", "verify_completion")
            and receipt.get("basis") == "reviewed_loading_execution"
        )
        and set(receipt.get("arms", ())) == press_outcome_arms(scope)
    )


def requests_press_intent(packet, mode):
    if mode in ("accept_transition", "accept_policy_transition") and packet.get(
        "pending_transition"
    ):
        return True
    request = packet.get("operation_review")
    if not request:
        return False
    if request["target"] == "successor":
        return mode in ("handoff", "correct_successor")
    return mode in (
        "keep_system0",
        "approve",
        "edit",
        "eef",
        "takeover",
        "repair_semantics",
    )
