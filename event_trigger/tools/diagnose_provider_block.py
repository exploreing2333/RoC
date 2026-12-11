#!/usr/bin/env python3
"""Export existing host-side refusal metadata; no API call or control operation."""

import argparse
import json
from pathlib import Path
import re

from event_trigger.policy_agent.robodojo.skill.network_recovery import (
    provider_rejection_diagnosis,
)


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def diagnose(run):
    blocks = sorted(run.glob("runs/*/private/codex/provider_blocked.json"))
    if len(blocks) != 1:
        raise ValueError("Expected one episode provider hold in this run directory")
    blocked = read(blocks[0])
    rows = [
        json.loads(line)
        for line in (run / "api/requests.jsonl").read_text().splitlines()
        if line.strip()
    ]
    matching = [
        row
        for row in rows
        if row.get("request_id") == blocked["request_id"]
        and row.get("http_status", 0) >= 400
    ]
    if not matching:
        raise ValueError("No rejected API request matches this held request")
    row = matching[-1]
    error = {
        key: row["upstream_error_" + key]
        for key in ("code", "type", "message")
        if row.get("upstream_error_" + key) is not None
    }
    health = read(run / "API_MODELS_HEALTH_CHECK.json", {})
    metadata = {
        key: row.get(key)
        for key in (
            "request",
            "http_status",
            "endpoint",
            "epoch",
            "step_id",
            "request_id",
            "decision_turn_id",
            "requested_model",
            "requested_effort",
            "forwarded_request_sha256",
            "forwarded_request_bytes",
            "input_items",
            "forwarded_images",
            "max_images",
            "history_context",
            "wall_seconds",
        )
    }
    value = dict(
        diagnosis=provider_rejection_diagnosis(error),
        error=error,
        request=metadata,
        latest_successful_request=next(
            (
                {
                    k: previous.get(k)
                    for k in ("request", "step_id", "http_status", "response_id")
                }
                for previous in reversed(rows[: rows.index(row)])
                if previous.get("http_status") == 200
            ),
            None,
        ),
        models_endpoint_check={
            key: health.get(key)
            for key in (
                "epoch",
                "upstream_host",
                "http_status",
                "requested_model_listed",
            )
        },
        models_check_does_not_clear_blocked_request=True,
        hold={
            key: blocked.get(key)
            for key in (
                "status",
                "thread_id",
                "turn_id",
                "step_id",
                "request_id",
                "scene_retained",
                "automatic_model_retry",
            )
        },
        release_requirement_source="local_framework_policy",
        unresolved=[
            "Exact triggering input and classifier origin are not disclosed.",
            "The provider must clarify gateway mapping versus an upstream rejection.",
        ],
        export_model_calls=0,
        export_physical_actions=0,
        credentials_included=False,
        private_reasoning_included=False,
        raw_request_or_images_included=False,
    )
    # Only explicit public error metadata is exported, with credential-shaped
    # substrings removed even if an upstream error unexpectedly echoed them.
    encoded = json.dumps(value, ensure_ascii=False)
    encoded = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", encoded)
    encoded = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~-]+", "Bearer [REDACTED]", encoded)
    return json.loads(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error(
            "Runtime diagnostic output must be outside the source/package tree"
        )
    result = diagnose(args.run_root.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                output=str(output),
                diagnosis=result["diagnosis"],
                model_calls=0,
                physical_actions=0,
            )
        )
    )


if __name__ == "__main__":
    main()
