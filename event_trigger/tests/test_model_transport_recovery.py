"""Single-layer network recovery cannot change or overlap physical control."""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import pytest

from event_trigger.policy_agent.robodojo.skill.model_transport import config, retry_delay
from event_trigger.policy_agent.robodojo.skill.decision_loop import _await_decision


def test_transport_preserves_native_auth_and_endpoint_without_builtin_override(
    tmp_path,
):
    auth = tmp_path / "auth.json"
    for kind, fields, endpoint in [
        (
            "chatgpt",
            dict(auth_mode="chatgpt", tokens=dict(access_token="fixture-secret")),
            "https://chatgpt.com/backend-api/codex",
        ),
        (
            "api",
            dict(auth_mode="apikey", OPENAI_API_KEY="fixture-secret"),
            "https://api.openai.com/v1",
        ),
    ]:
        auth.write_text(json.dumps(fields))
        before = auth.read_bytes()
        settings = config(auth)
        assert settings["model_provider"] == "hybrid_openai"
        assert "model_providers.openai" not in settings
        provider = settings["model_providers.hybrid_openai"]
        assert provider["base_url"] == endpoint
        assert provider["requires_openai_auth"] is True
        assert provider["request_max_retries"] == provider["stream_max_retries"] == 0
        assert provider["supports_websockets"] is True
        assert provider["stream_idle_timeout_ms"] == 300000
        assert "fixture-secret" not in json.dumps(settings)
        assert auth.read_bytes() == before


def test_circuit_cooldown_has_no_episode_failure_or_model_polling():
    assert [retry_delay(n) for n in range(1, 9)] == [
        10,
        20,
        60,
        120,
        240,
        300,
        300,
        300,
    ]


@pytest.mark.parametrize(
    "interrupt_timeout,terminal",
    [(False, "interrupted"), (True, "interrupted"), (False, "completed")],
)
def test_network_cancellation_needs_terminal_proof_and_retains_completed_race(
    tmp_path, interrupt_timeout, terminal
):
    error = dict(
        message="Reconnecting... waiting for network",
        codexErrorInfo=dict(responseStreamDisconnected=dict(httpStatusCode=None)),
        additionalDetails="Connection failed: error sending request",
    )
    params = dict(threadId="thread", turnId="turn")
    events = deque(
        [
            dict(method="error", params=dict(params, error=error, willRetry=True)),
            TimeoutError("interrupt ACK alone is not terminal proof"),
            dict(
                method="turn/completed",
                params=dict(
                    threadId="thread",
                    turn=dict(
                        id="turn",
                        status=terminal,
                        items=[
                            dict(
                                type="agentMessage",
                                phase="final_answer",
                                text='{"decision":{"mode":"eef"}}',
                            )
                        ],
                    ),
                ),
            ),
        ]
    )
    requests = []

    def request(method, body, timeout):
        requests.append((method, body))
        if method == "turn/interrupt":
            if interrupt_timeout:
                raise TimeoutError("unconfirmed interrupt receipt")
            return {}
        assert method == "thread/read"
        return dict(
            thread=dict(id="thread", turns=[dict(id="turn", status="inProgress")])
        )

    def next_message(timeout):
        e = events.popleft()
        if isinstance(e, BaseException):
            raise e
        return e

    policy = SimpleNamespace(
        thread_id="thread",
        workspace=tmp_path,
        timeout=900,
        _active_turn_id="turn",
        transport=SimpleNamespace(request=request, next_message=next_message),
    )
    rollout = SimpleNamespace(tick=31)
    if terminal == "completed":
        assert _await_decision(policy, "turn", rollout)["decision"]["mode"] == "eef"
    else:
        with pytest.raises(ConnectionError):
            _await_decision(policy, "turn", rollout)
    assert policy._active_turn_id is None
    assert rollout.tick == 31
    assert [m for m, _ in requests] == ["turn/interrupt", "thread/read"]
    recorded = [
        json.loads(line)
        for line in (tmp_path / "decision_events.jsonl").read_text().splitlines()
    ]
    assert all("timestamp" in row for row in recorded)
    assert any(row["event"] == "decision_network_reconnecting" for row in recorded)
    assert any(row["event"] == "decision_network_terminal_pending" for row in recorded)
    assert all("turn/start" != m for m, _ in requests)


def test_network_terminal_error_without_native_retry_needs_no_interrupt(tmp_path):
    error = dict(message="error sending request")
    events = deque(
        [
            dict(
                method="error",
                params=dict(
                    threadId="thread", turnId="turn", error=error, willRetry=False
                ),
            ),
            dict(
                method="turn/completed",
                params=dict(
                    threadId="thread",
                    turn=dict(id="turn", status="failed", error=error),
                ),
            ),
        ]
    )
    policy = SimpleNamespace(
        thread_id="thread",
        workspace=tmp_path,
        timeout=900,
        _active_turn_id="turn",
        transport=SimpleNamespace(
            next_message=lambda timeout: events.popleft(),
            request=lambda *a: pytest.fail("Unnecessary RPC"),
        ),
    )
    with pytest.raises(ConnectionError):
        _await_decision(policy, "turn", SimpleNamespace(tick=0))
    assert policy._active_turn_id is None
