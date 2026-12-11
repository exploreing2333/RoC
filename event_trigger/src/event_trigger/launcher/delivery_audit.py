"""Audit actual public actor deliveries, not hypothetical packet sizes or model thoughts."""

from pathlib import Path
import json

from .contract_view import decode_contract, digest, expanded


def read(path):
    return json.loads(path.read_text())


def visible_deliveries(path):
    records = {}
    for line in Path(path).open():
        if not any(
            marker in line[:256]
            for marker in ('"custom_tool_call_output"', '"function_call_output"')
        ):
            continue
        row = json.loads(line)
        payload = row.get("payload", {})
        if row.get("type") != "response_item" or payload.get("type") not in (
            "custom_tool_call_output",
            "function_call_output",
        ):
            continue
        blocks = payload.get("output")
        if isinstance(blocks, str):
            try:
                blocks = json.loads(blocks)
            except ValueError:
                continue
        if not isinstance(blocks, list):
            continue
        images = sum(
            isinstance(b, dict) and b.get("type") in ("input_image", "image")
            for b in blocks
        )
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") not in (
                "input_text",
                "text",
            ):
                continue
            try:
                value = json.loads(block.get("text", ""))
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and {
                "event",
                "input",
                "decision_contract",
            } <= set(value):
                records.setdefault(value["event"]["event_id"], []).append(
                    dict(timestamp=row.get("timestamp"), packet=value, images=images)
                )
    return records


def audit_run(root, *, require_final=False):
    root = Path(root).resolve()
    failures = []
    binding = root / "actor_binding.json"
    if not binding.exists():
        return dict(
            run=str(root), ok=False, pending=True, failures=["Actor not bound yet"]
        )
    binding = read(binding)
    delivered = visible_deliveries(binding["session_path"])
    types = {}
    generation = None
    reviewed = []
    for folder in sorted((root / "events").iterdir()):
        if not (folder / "delivered.json").exists():
            continue
        event = read(folder / "event.json")
        # A delivered but retired decision grants no execution. It is not a
        # missing ACK and its types must never leak into a refreshed context.
        if (folder / "retired.json").exists():
            continue
        if not (folder / "presentation_receipt.json").is_file():
            failures.append(event["event_id"] + ": native delivery bypassed v2")
            continue
        receipt = read(folder / "presentation_receipt.json")
        rendered = read(folder / "presentation.json")
        schema = read(folder / "schema.json")
        if generation != event.get("context_generation", 0):
            generation = event.get("context_generation", 0)
            types = {}
        matches = delivered.get(event["event_id"], [])
        matching = None
        for record in matches:
            view = record["packet"]
            if (
                view.get("input") == rendered["input"]
                and view.get("decision_contract") == rendered["decision_contract"]
                and view.get("types_added", {}) == rendered.get("types_added", {})
                and view.get("standing_context", {})
                == rendered.get("standing_context", {})
                and record["images"] == receipt["image_count"]
            ):
                matching = record
                break
        if matching is None:
            failures.append(
                event["event_id"] + ": complete public model delivery not found"
            )
            continue
        types.update(matching["packet"].get("types_added", {}))
        try:
            equal = decode_contract(
                matching["packet"]["decision_contract"], types
            ) == expanded(schema)
        except (KeyError, ValueError):
            equal = False
        checks = dict(
            schema_equal=equal,
            native_schema_identity=receipt["native_schema_sha256"] == digest(schema),
            native_input_identity=receipt["native_input_sha256"]
            == event["input_sha256"],
            native_evidence_equal=receipt["complete_current_evidence_equal"],
            exact_candidate_equal=receipt["candidate_commands_equal"],
            all_views_delivered=matching["images"] == receipt["image_count"],
            no_json_schema_patch="decision_schema" not in matching["packet"],
            delivery_ack=(folder / "presentation_ack.json").is_file(),
        )
        if not all(checks.values()):
            failures.append(
                event["event_id"]
                + ": "
                + ",".join(k for k, v in checks.items() if not v)
            )
        reviewed.append(
            dict(
                event_id=event["event_id"],
                step_id=event["step_id"],
                context_generation=generation,
                checks=checks,
                candidate_commands=receipt["current_candidate_commands"],
            )
        )
    terminal = (root / "result.json").exists()
    if require_final and not terminal:
        failures.append("Native/host terminal result not available yet")
    if not reviewed:
        failures.append("No actual compact actor decision delivered yet")
    if require_final and not any(r["candidate_commands"] for r in reviewed):
        failures.append("No complete actual candidate delivered")
    return dict(
        run=str(root),
        ok=not failures,
        pending=not terminal,
        reviewed_events=len(reviewed),
        events=reviewed,
        failures=failures,
        actual_model_delivery_verified=True,
        model_history_pruned=False,
    )
