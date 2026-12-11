"""Permit an exact aligned policy prefix without inventing a press outcome.

This is motion permission within the current occurrence, never a semantic
commit, a failed-attempt receipt or authority for agent-generated motion.
"""


def eligible(packet):
    review = packet.get("press_review") or {}
    states = review.get("states") or {}
    goals = (packet.get("mixed_control") or {}).get("goals") or {}
    return bool(
        packet.get("owner") == "system0"
        and not packet.get("rollout_finished")
        and packet.get("system0_proposal")
        and not review.get("verified_outcome")
        and goals
        and set(goals.values()) == {"press"}
        and states
        and set(states.values()) == {"unloaded"}
    )


def approved(cycles, packet, response):
    assessment = response.get("assessment") or {}
    actions = response.get("press_actions") or {}
    if not (
        eligible(packet)
        and response.get("mode") == "approve"
        and isinstance(actions, dict)
        and "load" in actions.values()
        and assessment.get("execution_status") in ("progressing", "uncertain")
        and assessment.get("intent_status") == "aligned"
        and not any(
            response.get(k) is not None
            for k in ("interaction_outcome", "edit", "target")
        )
    ):
        return False
    # Public availability is not an executed receipt. Recheck the actual
    # current-occurrence cycles before relaxing any native motion bound.
    states = packet["press_review"]["states"]
    step = packet.get("step_id", -1)
    return bool(
        set(cycles) == set(states)
        and all(
            all(type(c.get(k)) is int for k in ("start", "low", "end"))
            and 0 <= c["start"] < c["low"] < c["end"] <= step
            for c in cycles.values()
        )
    )
