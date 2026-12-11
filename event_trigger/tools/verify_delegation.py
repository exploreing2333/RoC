#!/usr/bin/env python3
"""Audit delegated receipts and actual usage without model/physics calls."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from event_trigger.launcher.delegated_usage import DelegatedUsage
from event_trigger.launcher.delegation import validate_relay
from event_trigger.launcher.local_channel import atomic


def review_limit_errors(root, reviews, limit):
    """Only an evidenced same-worker zero-action correction may exceed a limit."""
    from event_trigger.launcher.correction_context import correction_context

    counts, previous, errors = {}, {}, []
    for review in reviews:
        worker = review["worker_id"]
        counts[worker] = counts.get(worker, 0) + 1
        if counts[worker] > limit:
            event_id = review["event_id"]
            try:
                folder = Path(root) / "delegation/events" / event_id
                event = json.loads(
                    (Path(root) / "events" / event_id / "event.json").read_text()
                )
                assignment = json.loads((folder / "assignment.json").read_text())
                before = previous.get(worker)
                if (
                    before is None
                    or not assignment.get("reuse_worker")
                    or assignment.get("correction_of_event_id") != before["event_id"]
                    or before["worker_thread_id"] != review["worker_thread_id"]
                ):
                    raise ValueError("No same-worker correction assignment")
                active = dict(
                    worker_id=worker,
                    thread_id=review["worker_thread_id"],
                    accepted_event_ids=[before["event_id"]],
                )
                packet = json.loads((folder / "view.json").read_text())["input"]
                receipt = correction_context(root, event, active, packet)
                if receipt is None or receipt["physical_actions"] != 0:
                    raise ValueError("No owning-host zero-action rejection")
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(
                    "Worker review limit exceeded without an evidenced correction: "
                    + event_id
                    + ": "
                    + str(error)
                )
        previous[worker] = review
    return errors


def verify(root):
    root = Path(root).resolve()
    DelegatedUsage(root).refresh()
    usage = json.loads((root / "controller_token_usage.json").read_text())
    errors, reviews, rotations = [], [], {}
    for path in sorted((root / "events").glob("*/event.json")):
        event = json.loads(path.read_text())
        if not Path(event["delivered_path"]).exists():
            continue
        try:
            staged = validate_relay(root, event)
            delivered = json.loads(Path(event["delivered_path"]).read_text())
            if delivered["evidence_recipient_thread_id"] != staged["worker_thread_id"]:
                errors.append("Wrong recipient: " + event["event_id"])
            if not (
                root / "delegation/events" / event["event_id"] / "relayed.json"
            ).exists():
                errors.append("Missing finalized relay: " + event["event_id"])
            rotations[staged["worker_id"]] = rotations.get(staged["worker_id"], 0) + 1
            view = json.loads(
                (
                    root / "delegation/events" / event["event_id"] / "view.json"
                ).read_text()
            )
            if (
                len([i for i in view["view_images"] if i.get("role") == "current_rgb"])
                != 3
            ):
                errors.append("Missing current cameras: " + event["event_id"])
            reviews.append(
                dict(
                    event_id=event["event_id"],
                    step_id=event["step_id"],
                    worker_id=staged["worker_id"],
                    worker_thread_id=staged["worker_thread_id"],
                    image_count=len(view["view_images"]),
                    decision_mode=staged["decision"]["mode"],
                )
            )
        except (OSError, ValueError, KeyError) as error:
            errors.append(event["event_id"] + ": " + str(error))
    config = json.loads((root / "config.json").read_text())
    limit = config["agent"].get("delegation", {}).get("max_reviews_per_worker", 12)
    from event_trigger.launcher.stage_memory import lifetime

    if lifetime(root) == "bounded_window":
        errors.extend(review_limit_errors(root, reviews, limit))
    by_role = {}
    for line in (root / "provider_token_events.jsonl").read_text().splitlines():
        row = json.loads(line)
        values = by_role.setdefault(row["role"], [])
        values.append(row["usage"]["input_tokens"])
    role_stats = {
        role: dict(
            responses=len(values),
            min_input=min(values),
            mean_input=sum(values) / len(values),
            max_input=max(values),
        )
        for role, values in by_role.items()
    }
    pumps = [
        json.loads(p.read_text())
        for p in (root / "delegation/workers").glob("*/pump_cursor.json")
    ]
    result_path = root / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    return dict(
        schema="hybrid.delegation-audit.v1",
        ok=not errors,
        errors=errors,
        completed=result is not None,
        native_success=result.get("native_success") if result else None,
        native_actions=result.get("native_actions") if result else None,
        delivered_reviews=len(reviews),
        workers=len(rotations),
        reviews_per_worker=rotations,
        input_usage_by_role=role_stats,
        usage=usage["usage"],
        window_pumps=len(pumps),
        completed_window_pumps=sum(p["phase"] == "window_done" for p in pumps),
        responses_per_review={
            role: stats["responses"] / len(reviews)
            for role, stats in role_stats.items()
        }
        if reviews
        else {},
        provider_response_accounting_complete=usage[
            "provider_response_accounting_complete"
        ],
        snapshot_minus_unique_tokens=usage["snapshot_minus_unique_tokens"],
        compactions=usage["context_compaction_generation"],
        reviews=reviews,
        scope="This one attempt, coordinator plus all decision workers",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    from event_trigger.paths import PROJECT_ROOT

    if args.report.resolve().is_relative_to(PROJECT_ROOT):
        parser.error("Runtime audit reports belong outside the package")
    report = verify(args.run)
    atomic(args.report, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "reviews"}, ensure_ascii=False
        )
    )
    raise SystemExit(0 if report["ok"] else 1)
