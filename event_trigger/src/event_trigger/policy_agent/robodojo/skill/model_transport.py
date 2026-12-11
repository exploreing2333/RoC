"""One host-owned retry layer on the same authenticated OpenAI endpoint."""

import json
from pathlib import Path

PROVIDER = "hybrid_openai"


def config(auth_file):
    # Inspect credential kind only; credentials remain in the native auth file.
    try:
        auth = json.loads(Path(auth_file).read_text())
    except FileNotFoundError:
        auth = {}
    chatgpt = auth.get("auth_mode") == "chatgpt" or bool(auth.get("tokens"))
    base = (
        "https://chatgpt.com/backend-api/codex"
        if chatgpt
        else "https://api.openai.com/v1"
    )
    # Codex reserves built-in provider IDs. A named definition preserves native
    # authentication and model selection while exposing supported retry knobs.
    return dict(
        model_provider=PROVIDER,
        **{
            "model_providers." + PROVIDER: dict(
                name="OpenAI (host-managed retries)",
                base_url=base,
                wire_api="responses",
                requires_openai_auth=True,
                supports_websockets=True,
                request_max_retries=0,
                stream_max_retries=0,
                stream_idle_timeout_ms=300000,
            )
        },
    )


def retry_delay(failures):
    """Three quick attempts, then one half-open attempt per bounded cooldown.

    This parks model calls, never the scene outcome. There is no retry-count
    termination or task-failure inference during an infrastructure outage.
    """
    if failures < 3:
        return (10, 20)[max(0, failures - 1)]
    return min(300, 60 * 2 ** min(failures - 3, 3))


def diagnosis(error):
    text = json.dumps(error).lower()
    return dict(
        category=(
            "network_timeout"
            if "timed out" in text or "timeout" in text
            else "provider_capacity"
            if "capacity" in text or "overload" in text
            else "network_connection"
        ),
        transient=True,
        physical_actions=0,
    )
