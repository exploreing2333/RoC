"""Codex port, reusing the bundled persistent GPT-as-Policy transport/loop."""

from pathlib import Path
from typing import Any, Protocol

from event_trigger.policy_agent.robodojo.skill.run import CodexPolicy
from event_trigger.policy_agent.robodojo.skill.transport import StdioAppServer


class DecisionTransport(Protocol):
    def request(self, method: str, params: dict, timeout: float) -> dict: ...
    def notify(self, method: str, params: dict) -> None: ...
    def next_message(self, timeout: float) -> dict: ...
    def close(self) -> None: ...


def create_policy(workspace, codex, *, transport_factory=StdioAppServer, timeout=900):
    """One persistent thread, exact per-turn schema, terminal turn before dispatch."""
    return CodexPolicy(
        Path(workspace),
        codex,
        transport_factory=transport_factory,
        timeout=timeout,
        method="gpt_only",
    )
