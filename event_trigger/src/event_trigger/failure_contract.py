"""Only explicitly configured irreversible outcomes authorize actor stopping."""

from copy import deepcopy


def configured():
    from . import bindings

    value = deepcopy(
        (bindings._settings or {}).get("agent", {}).get("failure_contract")
    )
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"irreversible_conditions"}:
        raise ValueError("failure_contract requires irreversible_conditions only")
    rows = value["irreversible_conditions"]
    if not isinstance(rows, list):
        raise ValueError("irreversible_conditions must be a list")
    identifiers = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "criterion"}
            or any(not isinstance(v, str) or not v.strip() for v in row.values())
        ):
            raise ValueError(
                "Each irreversible condition requires an id and visible criterion"
            )
        if row["id"] in identifiers or row["id"] in ("other", "sustained_target_loss"):
            raise ValueError(
                "Irreversible condition IDs must be distinct and nonreserved"
            )
        identifiers.add(row["id"])
    return value if rows else None


def filter_decisions(packet):
    """Publish stopping only when this run explicitly supplies failure criteria."""
    contract = configured()
    if contract is not None and "stop" in packet["allowed_decisions"]:
        packet["failure_contract"] = contract
    else:
        packet["allowed_decisions"] = [
            mode for mode in packet["allowed_decisions"] if mode != "stop"
        ]
        packet.pop("failure_contract", None)


def validate_stop(session, evidence):
    """Validate an explicit run criterion and current citation, never task GT."""
    condition = evidence.get("stop_condition")
    declared = {
        r["id"] for r in (configured() or {}).get("irreversible_conditions", [])
    }
    if condition not in declared:
        raise ValueError(
            "Stop requires an explicitly configured irreversible outcome. "
            "Missing visibility, uncertainty and unfinished work do not qualify."
        )
    steps = evidence.get("stop_observation_steps")
    if (
        not isinstance(steps, list)
        or len(steps) != 1
        or type(steps[0]) is not int
        or steps[0] != int(session.task.take_action_cnt)
    ):
        raise ValueError("An irreversible outcome must cite the current observation")
    return "gpt_irreversible_failure:" + condition
