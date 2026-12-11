"""Same-thread wakeup eligibility. No simulator restart or action replay."""

import json
import re

NETWORK_CONTINUE_DELAYS = (10, 20, 30, 60)


def retry_delay(attempt):
    """Bound request frequency, not the number of recoverable failures."""
    return NETWORK_CONTINUE_DELAYS[min(attempt, len(NETWORK_CONTINUE_DELAYS) - 1)]


def is_provider_refusal(error):
    """An explicit content/safety block is not a transient transport failure."""
    text = json.dumps(error, ensure_ascii=False).lower()
    return any(
        marker in text
        for marker in (
            "prompt was flagged",
            "misalignment_policy_violation",
            "content_policy_violation",
            "blocked by safety",
            "safety refusal",
        )
    ) or ("invalid_prompt" in text and "usage policy" in text)


def provider_rejection_diagnosis(error):
    """Host-only observations, separating a reported flag from a known stop code.

    A gateway's generic invalid_prompt plus message does not establish the
    underlying classifier, a specific offending datum, or an account ban.
    This diagnostic never changes retry eligibility or authorizes execution.
    """
    codes = set()

    def inspect(value):
        if isinstance(value, dict):
            code = value.get("code")
            if isinstance(code, str):
                codes.add(code)
            for key in ("error", "cause"):
                if key in value:
                    inspect(value[key])
        elif isinstance(value, str):
            try:
                nested = json.loads(value)
            except ValueError:
                return
            if isinstance(nested, dict):
                inspect(nested)

    inspect(error)
    text = json.dumps(error, ensure_ascii=False)
    content_rejection = is_provider_refusal(error)
    safety_codes = {"misalignment_policy_violation", "content_policy_violation"}
    return dict(
        category="provider_reported_content_rejection"
        if content_rejection
        else "other_provider_error",
        structured_error_codes=sorted(codes),
        classification_basis=(
            "structured_error_code"
            if codes & safety_codes
            else "provider_message"
            if content_rejection
            else "unclassified"
        ),
        conversation_stop_code_observed="misalignment_policy_violation" in codes,
        account_block_status="not_established_by_this_error",
        exact_trigger_status="not_disclosed_by_provider",
        provider_request_ids=list(
            dict.fromkeys(
                re.findall(r"(?i)request[ _-]?id\s*[:=]\s*([a-z0-9_-]+)", text)
            )
        ),
        automatic_model_retry=False,
        extra_model_calls=0,
    )


def is_network_error(error):
    text = json.dumps(error, ensure_ascii=False).lower()
    if is_provider_refusal(error) or any(
        (
            s in text
            for s in (
                "usage limit",
                "quota",
                "unauthorized",
                "authentication",
                "invalid api key",
                "permission denied",
                "invalid_prompt",
                "invalid prompt",
                "five rejected",
                "exceeds 5 cm",
                "credit balance exhausted",
                "spend limit",
                "project_spend_limit_exceeded",
                "organization_usage_limit_exceeded",
            )
        )
    ):
        return False

    def transient_status(value):
        if isinstance(value, dict):
            for key, item in value.items():
                normalized = key.lower().replace("_", "")
                if normalized in ("httpstatuscode", "statuscode", "httpstatus"):
                    if str(item) in ("408", "409", "429", "500", "502", "503", "504"):
                        return True
                if transient_status(item):
                    return True
        elif isinstance(value, list):
            return any(transient_status(item) for item in value)
        return False

    return (
        transient_status(error)
        or bool(
            re.search(
                r"\bhttp(?:\s+status(?:\s+code)?)?\s*[:=]?\s*(?:408|409|429|500|502|503|504)\b",
                text,
            )
        )
        or any(
            s in text
            for s in (
                "readtimeout",
                "connecttimeout",
                "timeouterror",
                "read timeout",
                "connect timeout",
                "request timed out",
                "operation timed out",
                "timed out waiting for codex",
                "deadline exceeded",
                "stream disconnected",
                "responsestreamdisconnected",
                "error decoding response body",
                "network error",
                "connection reset",
                "connection closed",
                "connection timed out",
                "tls close_notify",
                "selected model is at capacity",
                "serveroverloaded",
                "server_overloaded",
                "server_is_overloaded",
                "temporarily overloaded",
                "temporarily unavailable",
                "rate limit reached",
                "rate_limit_exceeded",
                "too many requests",
                "workspace routing discovery failed",
                "connection failed",
                "error sending request",
                "service unavailable",
                "bad gateway",
                "gateway timeout",
            )
        )
    )


def terminal_turn(response, thread_id, turn_id):
    """A read-only probe can recover a missing terminal notification."""
    thread = (response or {}).get("thread", {})
    if thread.get("id") != thread_id:
        return None
    for turn in reversed(thread.get("turns", [])):
        if turn.get("id") == turn_id:
            return (
                turn
                if turn.get("status") in ("completed", "failed", "interrupted")
                else None
            )
    return None
