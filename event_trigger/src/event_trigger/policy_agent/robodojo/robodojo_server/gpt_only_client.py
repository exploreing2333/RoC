from .client import ARMS
from .validation import validate_response, validate_public_language


def validate_action(response, request):
    if (
        not isinstance(response, dict)
        or response.get("request_id") != request["request_id"]
    ):
        raise ValueError("Response must match the current observation request_id")
    if not isinstance(response.get("reason"), str) or not response["reason"].strip():
        raise ValueError("Brief visible evidence and action purpose are required")
    validate_public_language(response)
    mode = response.get("mode")
    if mode == "eef":
        if response.get("actions") not in (None, []):
            raise ValueError(
                "Direct joint actions are not available in EEF-only evaluation"
            )
        if set(response.get("target", {})) != set(ARMS):
            raise ValueError("EEF action requires explicit left and right targets")
        for arm in ARMS:
            validate_response(
                dict(response, target=response["target"][arm]),
                dict(request, current_eef=request["current_eef"][arm]),
            )
    else:
        raise ValueError(
            "GPT-only supports bounded EEF actions only; no joint/approve/edit/stop"
        )
