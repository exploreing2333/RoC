"""Actual single-attempt cost accounting and an explicit comparison target."""

from collections import Counter
import json
from pathlib import Path


def response_costs(path):
    pending, seen, groups = [], set(), {}
    for line in Path(path).open():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        p = row.get("payload", {})
        if row.get("type") == "response_item" and p.get("type") in (
            "function_call",
            "custom_tool_call",
        ):
            pending.append(p.get("name", "").rsplit(".", 1)[-1])
        if row.get("type") != "token_usage_record":
            continue
        record = p.get("record", p)
        identity = record.get("response_id")
        if not identity or identity in seen:
            continue
        seen.add(identity)
        # A no-tool final is its own response, not another preceding wait.
        key = (
            "wait_only"
            if pending and set(pending) == {"wait"}
            else "other_tools"
            if pending
            else "no_tool"
        )
        pending = []
        group = groups.setdefault(key, Counter())
        group["responses"] += 1
        usage = record.get("usage", {})
        group.update(
            {
                k: usage.get(k, 0)
                for k in (
                    "input_tokens",
                    "cached_input_tokens",
                    "output_tokens",
                    "total_tokens",
                )
            }
        )
    return dict(
        provider_responses=len(seen),
        groups=groups,
        total_tokens=sum(g["total_tokens"] for g in groups.values()),
        accounting="Unique provider responses; cached input is a subset of input.",
    )


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def attempt(root):
    root = Path(root).resolve()
    result = read(root / "result.json", {})
    usage = read(root / "controller_token_usage.json", {})
    finalized = read(root / "TOKEN_FINALIZATION.json", {})
    if usage:
        total = usage.get("usage", {}).get("total_tokens")
        # A host-driven actor emits a final message after every decision. Only
        # the post-close receipt establishes final usage for its whole episode.
        host_driven = (
            read(root / "launch_manifest.json", {}).get("controller") == "codex"
        )
        final = finalized.get(
            "tokens_finalized",
            False if host_driven else bool(usage.get("actor_finished_at")),
        )
        source = usage.get("source_path")
    else:
        snapshot = read(
            root / "token_usage.json", read(root / "private/token_usage.json", {})
        )
        total = snapshot.get("usage", {}).get("total", {}).get("totalTokens")
        # Original GPT-as-Policy writes complete only on a native ending.
        final = bool(result.get("complete"))
        source = None
    native = result.get("native_success")
    incomplete = result.get("reason") in (
        "host_exception_incomplete",
        "operator_cancelled",
        "gpt_token_budget_exhausted",
    )
    finished = bool(result) and type(native) is bool and not incomplete
    return dict(
        root=str(root),
        total_tokens=total,
        finalized=bool(final),
        completed=finished,
        native_success=native,
        response_costs=response_costs(source)
        if source and Path(source).exists()
        else None,
    )


def compare(run, reference, *, target_ratio=1 / 3):
    if not 0 < target_ratio <= 1:
        raise ValueError("Target ratio must be positive and at most one")
    current, baseline = attempt(run), attempt(reference)
    a, b = current["total_tokens"], baseline["total_tokens"]
    ratio = a / b if type(a) is int and type(b) is int and b > 0 else None
    ready = all(row["completed"] and row["finalized"] for row in (current, baseline))
    target_met = bool(ready and ratio is not None and ratio <= target_ratio)
    return dict(
        current=current,
        reference=baseline,
        target_ratio=target_ratio,
        actual_ratio=ratio,
        ready=ready,
        cost_target_met=target_met,
        native_validation_passed=bool(ready and current["native_success"]),
        acceptance_passed=bool(target_met and current["native_success"]),
        target_is_not_a_stop_budget=True,
        scope="One actual attempt per side; no retired fees or estimated savings subtracted. "
        "A cost ratio alone does not establish equal task performance or matched model/policy settings.",
    )
