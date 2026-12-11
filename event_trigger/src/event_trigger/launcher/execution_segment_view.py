"""Delegated history navigation; full public segment details stay hash-bound on disk."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path


FIELD = "new_execution_segments"
POINTER = "/input/" + FIELD
SOURCES = ("SYSTEM0_POLICY", "RULE_EEF", "GPT_ACTION", "GPT_RETURN_INITIAL_JOINTS")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def record_id(view):
    return "execution_segments_" + view["event"]["event_id"]


def summary(view):
    """A constant number of navigation fields, never motion/outcome evidence."""
    rows = view["input"][FIELD]
    if not isinstance(rows, list):
        raise ValueError("Original public execution segments must be a list")
    sources = {
        source: dict(segments=0, executed_steps=0) for source in (*SOURCES, "other")
    }
    first, last, maximum, executed, contiguous = None, None, None, 0, True
    for row in rows:
        start, end, count = (
            row[key] for key in ("start_tick", "end_tick", "executed_steps")
        )
        if (
            any(type(value) is not int for value in (start, end, count))
            or start < 0
            or end < start
            or count < 0
        ):
            raise ValueError(
                "Public execution segment has an invalid acknowledged interval"
            )
        contiguous = (
            contiguous and (last is None or start == last) and count == end - start
        )
        if count:
            first = start + 1 if first is None else min(first, start + 1)
            maximum = end if maximum is None else max(maximum, end)
        last = end
        executed += count
        source = row.get("source")
        group = sources[source if source in SOURCES else "other"]
        group["segments"] += 1
        group["executed_steps"] += count
    binding = view.get("worker_binding", {})
    reference = dict(
        record_id=record_id(view),
        pointer=POINTER,
        sha256=digest(rows),
        binding={
            key: binding[key]
            for key in (
                "worker_id",
                "thread_id",
                "input_sha256",
                "native_compactions",
                "delivery_epoch",
            )
            if key in binding
        },
        event_id=view["event"]["event_id"],
    )
    native_path = view["event"].get("input_path")
    if native_path:
        reference["path"] = str(
            Path(native_path).parents[2]
            / "delegation/events"
            / view["event"]["event_id"]
            / "view.json"
        )
    return dict(
        protocol="execution_segment_index_v1",
        details_not_inlined=True,
        segment_count=len(rows),
        ack_range=[first, maximum] if first is not None else None,
        executed_steps=executed,
        contiguous=contiguous,
        source_counts=sources,
        detail_reference=reference,
        query=dict(kind="record", record_id=reference["record_id"]),
        meaning="Navigation counts/interval only; this index delivers no segment target, measured EEF or outcome details. "
        "Original details remain in the exact delivery.view_sha256-bound public view. "
        "record optionally accepts segment_range:[first,last], zero-based inclusive; "
        "fields:[new_execution_segments] reads the full original field. "
        "Use history for actual ACK actions/RGB; no detail or action approval is implied.",
    )


def restore(index, view):
    """Resolve an exact current reference; never claim that resolution was transported."""
    if index != summary(view):
        raise ValueError(
            "Execution segment reference differs from its exact public source"
        )
    return deepcopy(view["input"][FIELD])


def record(view, identifier, selection=None):
    if identifier != record_id(view) or FIELD not in view["input"]:
        raise ValueError("Execution segment record is not the current public field")
    rows = view["input"][FIELD]
    index = summary(view)
    if selection is None:
        selected = rows
    else:
        if (
            not isinstance(selection, list)
            or len(selection) != 2
            or any(type(value) is not int for value in selection)
            or not 0 <= selection[0] <= selection[1] < len(rows)
        ):
            raise ValueError("Select an existing zero-based inclusive segment range")
        selected = rows[selection[0] : selection[1] + 1]
    return dict(
        record_id=identifier,
        source="exact_hash_bound_current_view",
        detail_reference=index["detail_reference"],
        segment_count=len(rows),
        segment_range=selection,
        details_not_inlined=False,
        value=deepcopy(selected),
        value_sha256=digest(selected),
    )
