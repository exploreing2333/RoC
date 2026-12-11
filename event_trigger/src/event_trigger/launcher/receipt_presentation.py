"""Lossless references for repeated values inside one current evidence packet."""

from copy import deepcopy
import json


def compact(packet):
    result, seen = deepcopy(packet), {}

    def visit(value, pointer):
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
        if len(raw) >= 120 and isinstance(value, (dict, list, str)):
            if raw in seen:
                return {"presentation_ref": seen[raw]}
            seen[raw] = pointer
        if isinstance(value, dict):
            return {
                k: visit(v, pointer + "/" + k.replace("~", "~0").replace("/", "~1"))
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [visit(v, pointer + "/" + str(i)) for i, v in enumerate(value)]
        return value

    for key in ("new_execution_segments", "previous_result"):
        if key in result:
            result[key] = visit(result[key], "#/input/" + key)
    if expand(result) != packet:
        raise ValueError("Execution receipt presentation changed actual evidence")
    return result


def expand(packet):
    def resolve(value, trail=()):
        if isinstance(value, dict):
            if set(value) == {"presentation_ref"}:
                ref = value["presentation_ref"]
                if ref in trail or not ref.startswith("#/input/"):
                    raise ValueError("Invalid/cyclic current-packet reference")
                target = packet
                for key in ref[len("#/input/") :].split("/"):
                    key = key.replace("~1", "/").replace("~0", "~")
                    target = (
                        target[int(key)] if isinstance(target, list) else target[key]
                    )
                return resolve(target, (*trail, ref))
            return {k: resolve(v, trail) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v, trail) for v in value]
        return value

    return resolve(packet)
