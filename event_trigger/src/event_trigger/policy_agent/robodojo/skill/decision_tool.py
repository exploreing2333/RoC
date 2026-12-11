"""Opt-in continuous decision transport; native action contracts stay authoritative.

A complete tool request remains pending until the host replies. Only that
bound request can authorize dispatch. Code-mode exec may yield meanwhile.
Pending replies, uncertain dispatch and
provider terminal receipts are distinct; no synthetic remote-turn completion.
"""

import json
from copy import deepcopy

from ..io import ControllerContractError, InputError

NAME = "submit_decision"
GUIDE = (
    "Use submit_decision({request_id: current input.request_id, decision: {mode,...chosen fields}}) "
    "for each current event. Its blocking result contains the next actual event and RGB. "
    "Inspect that result before another decision; never submit multiple decisions concurrently. "
    "In this pinned code-mode interface the returned value is a STRING: each line is "
    "text or an image data URL, not r.content. Use this exact forwarding pattern: "
    "const r=await tools.submit_decision({request_id:CURRENT,decision:DECISION}); "
    'for(const line of r.split("\\n")){if(line.startsWith("data:image/")) '
    'image({image_url:line,detail:"original"});else if(line)text(line);} '
    'Start the exec with // @exec: {"yield_time_ms":120000,"max_output_tokens":32000} '
    "on its own first line. If exec yields, functions.wait on that SAME cell with "
    "yield_time_ms=120000 and max_tokens=32000 until completion. A long physical "
    "operation is not a new review event; never repeat the decision call or issue "
    "short polling calls. Never print image data or string keys. "
    "Continue in this same turn until the host returns stage_boundary or rollout_finished; "
    "the host closes that turn. Select the mode from the current view and submit its shortest offered form. Evidence tools remain available. "
    "The native decision_contract, identities, bounds, ownership and completion rules are unchanged."
)
SPEC = dict(
    name=NAME,
    description=GUIDE,
    inputSchema=dict(
        type="object",
        additionalProperties=False,
        properties=dict(
            request_id=dict(type="string", minLength=1),
            decision=dict(
                type="object",
                properties=dict(mode=dict(type="string")),
                required=["mode"],
                additionalProperties=True,
            ),
        ),
        required=["request_id", "decision"],
    ),
)


def enabled(policy):
    return getattr(policy, "decision_transport", "completed_turn") == "continuous_tool"


def capture(policy, rollout, event):
    """Hold a complete server request; no robot dispatch occurs in this method."""
    from .decision_contract import validate_shape

    if getattr(policy, "_pending_decision_call", None) is not None:
        raise ControllerContractError("Overlapping decision tool calls")
    params = event["params"]
    if getattr(policy, "_tool_delivery", None) is not None:
        raise ControllerContractError(
            "Decision arrived before the previous view delivery receipt"
        )
    if params.get("turnId") != policy._active_turn_id or not params.get("callId"):
        raise ControllerContractError(
            "Decision tool lacks the active turn/call identity"
        )
    key = (params["turnId"], params["callId"])
    seen = getattr(policy, "_decision_tool_calls", set())
    if key in seen:
        raise ControllerContractError("Decision tool call repeated; refusing replay")
    policy._decision_tool_calls = seen | {key}
    policy._pending_decision_call = deepcopy(event)
    from .tool_view_proof import require_visible

    require_visible(policy)
    args = params.get("arguments")
    validate_shape(args, SPEC["inputSchema"])
    if args["request_id"] != rollout.request["request_id"]:
        raise InputError("Stale request_id; no action executed. Use the current event.")
    if getattr(policy, "_view_epoch", 0) != getattr(policy, "_evidence_epoch", 0):
        raise InputError(
            "Context changed; review the freshly redelivered current event before deciding. No action executed."
        )
    return dict(decision=args["decision"])


def reply(policy, inputs, *, ending=False):
    """Send once; native receipt and later public model delivery are distinct."""
    event = getattr(policy, "_pending_decision_call", None)
    if event is None:
        raise ControllerContractError(
            "No bound paused tool call for execution feedback"
        )
    content = [
        dict(type="inputText", text=item["text"])
        if item["type"] == "text"
        else dict(type="inputImage", imageUrl=item["url"])
        for item in inputs
    ]
    result = dict(success=True, contentItems=content)
    if not ending:
        from .tool_view_proof import expect

        expect(policy, inputs)
    # A failed/uncertain write ends this attempt; never re-dispatch or re-reply.
    policy._tool_delivery = dict(
        call_id=event["params"]["callId"],
        result=result,
        ending=ending,
        acknowledged=False,
    )
    policy._pending_decision_call = None
    policy.transport.reply(event["id"], result)


def acknowledge(policy, item):
    receipt = getattr(policy, "_tool_delivery", None)
    if not receipt or item.get("id") != receipt["call_id"]:
        return False
    if (
        item.get("status") != "completed"
        or item.get("success") is not True
        or item.get("contentItems") != receipt["result"]["contentItems"]
    ):
        raise ControllerContractError(
            "Decision tool result lacks an exact native delivery receipt"
        )
    receipt["acknowledged"] = True
    return True


def require_dispatch_boundary(policy):
    event = getattr(policy, "_pending_decision_call", None)
    if (
        event is None
        or event["params"].get("turnId") != policy._active_turn_id
        or getattr(policy, "_tool_delivery", None) is not None
    ):
        raise ControllerContractError(
            "Physical execution requires one bound paused decision tool"
        )


def finish_stage(policy, rollout, *, done=False):
    """End only at a real semantic boundary/terminal, before native retirement."""
    from .decision_loop import _await_decision, _record

    if policy._active_turn_id is None:
        return
    turn_id = policy._active_turn_id
    reply(
        policy,
        [
            dict(
                type="text",
                text=json.dumps(
                    dict(
                        rollout_finished=done,
                        stage_boundary=not done,
                        instruction="The host recorded the decision and is closing this turn.",
                        result=rollout.result if done else None,
                    )
                ),
            )
        ],
        ending=True,
    )
    try:
        _await_decision(policy, turn_id, rollout, finish_only=True)
    except ConnectionError:
        # The prior operation already has its durable completed receipt. A
        # confirmed failed model continuation is not permission to replay it.
        if policy._active_turn_id is not None:
            raise
    policy._tool_delivery = None
    _record(
        policy,
        "decision_stream_closed",
        step_id=rollout.tick,
        turn_id=turn_id,
        native_turn_terminal=True,
        physical_actions=0,
    )
