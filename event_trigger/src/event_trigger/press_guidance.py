"""Select advisory loading guidance from public stage text or declared intent.

System0.5 is the monitor semantic provider. Read its committed current subtask,
not the task name, instruction, completed memory or an unaccepted successor.
This text routing cannot declare arms, authorize motion or establish success.
"""

import re

LOADING_GUIDE = "context/skills/robot-hybrid-router/references/loading-interface.md"
_PRESS = re.compile(
    r"\b(?:press(?:ing)?|depress(?:ing)?|push(?:ing)?\s+(?:down\s+)?(?:the\s+|a\s+)?(?:\w+\s+){0,3}(?:button|switch|plunger))\b",
    re.I,
)
_NEGATED = re.compile(
    r"\b(?:do\s+not|don\x27t|avoid|stop|without)\s+(?:press(?:ing)?|depress(?:ing)?|push(?:ing)?)\b",
    re.I,
)


def source(packet):
    text = (packet.get("system05") or {}).get("current_subtask")
    if isinstance(text, str) and _PRESS.search(text) and not _NEGATED.search(text):
        return "system05_current_subtask"
    scope = packet.get("mixed_control") or {}
    if (
        isinstance(packet.get("press_review"), dict)
        or bool(scope.get("press_motion"))
        or "press" in (scope.get("goals") or {}).values()
        or bool((packet.get("operation_review") or {}).get("press_arms"))
    ):
        return "declared_press_operation"
    return None
