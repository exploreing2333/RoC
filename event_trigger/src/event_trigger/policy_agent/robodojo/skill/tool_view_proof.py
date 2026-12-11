"""Verify code-mode actually forwarded the current view before another action.

Only public tool outputs are inspected. Provider reasoning and tool-completion
receipts cannot establish that text/images reached the actor. The archive cursor
starts at the reply, preventing an older or neighboring view from granting motion.
"""

import hashlib
import json

from ..io import ControllerContractError, InputError


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _text(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def expect(policy, inputs):
    if not getattr(policy, "_require_public_tool_delivery", False):
        return
    accounting = getattr(policy, "accounting", None)
    if accounting is None:
        raise ControllerContractError(
            "Continuous decisions require public delivery accounting"
        )
    accounting.refresh()
    policy._expected_public_view = dict(
        offset=accounting.archive.stat().st_size,
        texts=[_text(p["text"]) for p in inputs if p["type"] == "text"],
        images=[_hash(p["url"]) for p in inputs if p["type"] == "image"],
    )


def _matches(output, expected):
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            return False
    if not isinstance(output, list):
        return False
    # A complete view and its ordered image attachments must be in this same
    # public output; arbitrary strings containing image URLs are not pixels.
    texts = [
        _text(b.get("text"))
        for b in output
        if isinstance(b, dict) and b.get("type") in ("input_text", "text")
    ]
    images = [
        _hash(b.get("image_url", b.get("url", "")))
        for b in output
        if isinstance(b, dict)
        and b.get("type") in ("input_image", "image")
        and isinstance(b.get("image_url", b.get("url", "")), str)
    ]
    return all(t in texts for t in expected["texts"]) and images == expected["images"]


def require_visible(policy):
    expected = getattr(policy, "_expected_public_view", None)
    if expected is None:
        return  # Initial view was supplied directly through turn/start.input.
    accounting = policy.accounting
    accounting.refresh()
    with accounting.archive.open("rb") as stream:
        stream.seek(expected["offset"])
        for line in stream:
            if not line.endswith(b"\n"):
                break
            # Do not inspect reasoning or arbitrary model content as evidence.
            if not any(
                k in line[:256]
                for k in (b'"custom_tool_call_output"', b'"function_call_output"')
            ):
                continue
            row = json.loads(line)
            payload = row.get("payload", {})
            if row.get("type") != "response_item" or payload.get("type") not in (
                "custom_tool_call_output",
                "function_call_output",
            ):
                continue
            if _matches(payload.get("output"), expected):
                policy._last_public_view_proof = dict(
                    channel="public_tool_output",
                    timestamp=row.get("timestamp"),
                    image_sha256=expected["images"],
                    text_count=len(expected["texts"]),
                )
                policy._expected_public_view = None
                return
    # Reset only delivery caches; retain the actual provider turn/history and
    # this pending request so it can receive a full current view with zero motion.
    from .decision_loop import _reset_delivery_context

    active = policy._active_turn_id
    _reset_delivery_context(policy)
    policy._active_turn_id = active
    raise InputError(
        "The complete current view and its image pixels were not forwarded "
        "to the conversation. No action executed. The next tool result redelivers them: "
        'split the returned string by newline; image({image_url:line,detail:"original"}) '
        "for data:image/ lines and text(line) for all other nonempty lines. "
        "If exec yields, wait on the same cell; do not repeat the call."
    )
