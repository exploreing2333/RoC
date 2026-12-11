"""Admission estimates for existing collaboration calls, never fabricated usage.

The provider reports a response after it has been charged. This guard reserves
room before delivering another view or creating another worker; it cannot impose
a provider-side hard cap or cancel an already-running model response.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

from .local_channel import atomic


class BudgetAdmissionBlocked(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(
            "Delegated model-call admission stopped before the next evidence delivery"
        )


def admit(root, operation, *, role="decision_worker", refresh=True):
    root = Path(root)
    config_path = root / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    agent = config.get("agent", {})
    limit = agent.get("max_total_tokens", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("agent.max_total_tokens must be a nonnegative integer")
    if limit == 0:
        return dict(
            schema="hybrid.delegated-call-admission.v1",
            operation=operation,
            role=role,
            allowed=True,
            limit=0,
            provider_hard_cap=False,
            reason="No delegated token budget configured",
        )
    options = agent.get("delegation", {})
    closeout = options.get("closeout_reserve_tokens", 200000)
    in_flight = options.get("inflight_response_reserve", 2)
    if (
        type(closeout) is not int
        or closeout < 0
        or type(in_flight) is not int
        or in_flight < 0
    ):
        raise ValueError("Delegation budget reserves must be nonnegative integers")
    if refresh:
        from .delegated_usage import DelegatedUsage

        DelegatedUsage(root).refresh()
    path = root / "controller_token_usage.json"
    usage = json.loads(path.read_text()) if path.exists() else {}
    # Snapshot accounting can lead unique journals while an actual response is
    # being flushed. Use the greater reported total without adding them twice.
    observed = max(
        usage.get("usage", {}).get("total_tokens", 0),
        usage.get("cumulative_snapshot_sum", {}).get("total_tokens", 0),
    )
    latest = []
    role_inputs = []
    for row in usage.get("agents", []):
        last = (row.get("last_usage") or {}).get("last") or {}
        if last.get("total_tokens"):
            latest.append(last["total_tokens"])
        if row.get("role") == role and last.get("input_tokens"):
            role_inputs.append(
                (
                    (row.get("last_usage") or {}).get("timestamp", ""),
                    last["input_tokens"],
                )
            )
    next_input = max(
        (value for _, value in sorted(role_inputs)[-3:]),
        default=64000 if role == "decision_worker" else 32000,
    )
    expected = (next_input * 6 + 4) // 5 + 4096
    outstanding = in_flight * max(latest, default=expected)
    required = closeout + outstanding + expected
    allowed = not limit or observed + required < limit
    receipt = dict(
        schema="hybrid.delegated-call-admission.v1",
        operation=operation,
        role=role,
        allowed=allowed,
        observed_total_tokens=observed,
        limit=limit,
        estimated_next_response_tokens=expected,
        inflight_reserve_tokens=outstanding,
        closeout_reserve_tokens=closeout,
        required_headroom_tokens=required,
        checked_at=datetime.now(timezone.utc).isoformat(),
        measurement="Actual reported usage plus explicit admission estimates; no estimated usage is billed",
        provider_hard_cap=False,
    )
    if not allowed:
        stop = root / "delegation/budget_admission_stop.json"
        if not stop.exists():
            atomic(stop, receipt)
    return receipt


def require_admission(root, operation, *, role="decision_worker", refresh=True):
    receipt = admit(root, operation, role=role, refresh=refresh)
    if not receipt["allowed"]:
        raise BudgetAdmissionBlocked(receipt)
    return receipt
