"""Lossless table for brief ordered stage metadata, never motion/evidence rows."""

from copy import deepcopy
import json


REQUIRED = (
    "stage_instance",
    "at_ack",
    "completed_subtask",
    "accepted_successor",
    "record_id",
)
OPTIONAL = ("completion_basis", "effect_status")
ABSENT = {"absent": True}


def size(value):
    return len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


def expand(value):
    if not isinstance(value, dict) or value.get("format") != "ordered_stage_table_v1":
        return deepcopy(value)
    result = []
    for cells in value["rows"]:
        if len(cells) != len(value["columns"]):
            raise ValueError("Stage summary column count changed")
        row = {}
        for name, cell in zip(value["columns"], cells):
            if cell == ABSENT:
                continue
            row[name] = (
                value["labels"][cell]
                if name in ("completed_subtask", "accepted_successor")
                else deepcopy(cell)
            )
        row["record_id"] = value["record_id_prefix"] + row["stage_instance"]
        result.append(row)
    return result


def compact(cards):
    if not isinstance(cards, list) or not cards:
        return deepcopy(cards)
    for row in cards:
        if (
            not isinstance(row, dict)
            or set(row) - set(REQUIRED + OPTIONAL)
            or set(REQUIRED) - set(row)
            or not isinstance(row["stage_instance"], str)
            or type(row["at_ack"]) is not int
            or row["record_id"] != "stage_" + row["stage_instance"]
            or any(
                row[name] is not None and not isinstance(row[name], str)
                for name in ("completed_subtask", "accepted_successor")
            )
            or any(name in row and not isinstance(row[name], str) for name in OPTIONAL)
        ):
            return deepcopy(cards)
    columns = [name for name in REQUIRED if name != "record_id"]
    columns += [name for name in OPTIONAL if any(name in row for row in cards)]
    labels, rows = [], []
    for card in cards:
        row = []
        for name in columns:
            if name not in card:
                row.append(deepcopy(ABSENT))
            elif name in ("completed_subtask", "accepted_successor"):
                if card[name] not in labels:
                    labels.append(card[name])
                row.append(labels.index(card[name]))
            else:
                row.append(deepcopy(card[name]))
        rows.append(row)
    value = dict(
        format="ordered_stage_table_v1",
        columns=columns,
        labels=labels,
        record_id_prefix="stage_",
        rows=rows,
        guide="Each ordered row is one occurrence. Rows follow columns; subtask/successor cells index labels. "
        "record_id=record_id_prefix+stage_instance. Repeated labels retain separate rows and provenance.",
    )
    if expand(value) != cards:
        raise ValueError("Stage table changed ordered public occurrence metadata")
    return value if size(value) < size(cards) else deepcopy(cards)
