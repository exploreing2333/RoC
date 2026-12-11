"""Reversible full-candidate axis series and mechanical, nonsemantic guidance."""

from copy import deepcopy

FIELDS = ("eef_um", "center_um", "rotation_mdeg", "opening_ppm")
AXES = ("x", "y", "z")
GUIDE = (
    "motion retains EVERY command: rows follows standing_context.candidate_motion_columns; otherwise series is command-ordered, scalar=repeated. "
    "action/queue_index are exact. Per arm: eef_um/center_um=xyz deltas from current measured native EEF; rotation_mdeg=world xyz rotvec; "
    'opening_ppm=closed0/open1000000; center_um="eef_um" reuses equal deltas. mechanics=EEF-axis move/opening grip direction runs (+,-,=); '
    "no intent/alignment/safety/object/outcome verdict. Inspect all commands; cache grants no approval."
)


def series(values):
    return values[0] if values and all(item == values[0] for item in values) else values


def unpack(value, count):
    values = value if isinstance(value, list) else [value] * count
    if len(values) != count:
        raise ValueError("Candidate series length differs from valid command count")
    return values


def encode(table, columns):
    expected = ["action", "queue_index"] + [
        arm + "_" + field
        for arm in ("left", "right")
        for field in (
            *["native_EEF_delta_um_" + axis for axis in AXES],
            *["nominal_center_delta_um_" + axis for axis in AXES],
            *["rotation_delta_world_rotvec_mdeg_" + axis for axis in AXES],
            "opening_command_ppm",
        )
    ]
    if (
        columns != expected
        or not table
        or any(len(row) != len(columns) for row in table)
    ):
        raise ValueError("Unsupported complete candidate table layout")
    count = len(table)
    result = dict(
        count=count,
        action=series([row[0] for row in table]),
        queue_index=series([row[1] for row in table]),
    )
    for offset, arm in ((2, "left"), (12, "right")):
        data = {}
        for field, start in (("eef_um", 0), ("center_um", 3), ("rotation_mdeg", 6)):
            data[field] = {
                axis: series([row[offset + start + i] for row in table])
                for i, axis in enumerate(AXES)
            }
        if data["center_um"] == data["eef_um"]:
            data["center_um"] = "eef_um"
        data["opening_ppm"] = series([row[offset + 9] for row in table])
        result[arm] = data
    rows = dict(count=count, rows=deepcopy(table))
    import json

    if len(json.dumps(rows, separators=(",", ":"))) < len(
        json.dumps(result, separators=(",", ":"))
    ):
        result = rows
    if decode(result) != table:
        raise ValueError("Candidate presentation lost an exact command value")
    return result


def decode(value):
    count = value["count"]
    if "rows" in value:
        if len(value["rows"]) != count or any(len(row) != 22 for row in value["rows"]):
            raise ValueError("Complete candidate row layout changed")
        return deepcopy(value["rows"])
    rows = [
        [a, q]
        for a, q in zip(
            unpack(value["action"], count), unpack(value["queue_index"], count)
        )
    ]
    for arm in ("left", "right"):
        data = value[arm]
        sequences = []
        for field in ("eef_um", "center_um", "rotation_mdeg"):
            item = data["eef_um"] if data[field] == "eef_um" else data[field]
            sequences.extend(unpack(item[axis], count) for axis in AXES)
        sequences.append(unpack(data["opening_ppm"], count))
        for i, row in enumerate(rows):
            row.extend(seq[i] for seq in sequences)
    return rows


def mechanics(value, state=None):
    """Direction runs use only own commands, without thresholding physical outcomes."""
    result = {}
    for arm, state_index in (("left", 6), ("right", 13)):
        if "rows" in value:
            offset = 2 if arm == "left" else 12
            axes = {
                axis: [row[offset + i] for row in value["rows"]]
                for i, axis in enumerate(AXES)
            }
            opening = [row[offset + 9] for row in value["rows"]]
        else:
            data = value[arm]
            axes = {axis: unpack(data["eef_um"][axis], value["count"]) for axis in AXES}
            opening = unpack(data["opening_ppm"], value["count"])
        axis = max(AXES, key=lambda key: max(abs(v) for v in axes[key]))

        def runs(values, initial):
            previous = initial
            groups = []
            for i, item in enumerate(values, 1):
                direction = "+" if item > previous else "-" if item < previous else "="
                if groups and groups[-1][2] == direction:
                    groups[-1][1] = i
                else:
                    groups.append([i, i, direction])
                previous = item
            return (
                groups
                if len(groups) <= 6
                else {"runs": len(groups), "pattern": "varying; inspect full series"}
            )

        initial = (
            round(state[state_index] * 1000000)
            if isinstance(state, list) and len(state) == 14
            else opening[0]
        )
        result[arm] = dict(
            axis=axis, move=runs(axes[axis], 0), grip=runs(opening, initial)
        )
    return result
