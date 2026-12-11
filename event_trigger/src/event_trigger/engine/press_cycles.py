"""Causal press-attempt phases from existing decisions and actual robot ACKs.

An intended load is not contact or actuation. A subsequent local alignment does
not erase the unresolved effect of an unloaded attempt. No task state is read.
"""

from copy import deepcopy
from .interaction_geometry import coordinate, directions, lateral_distance, shifted
from event_trigger.policy_agent.robodojo.io import ControllerContractError

UNLOAD_M = 0.002  # own-motion sampling boundary, never target actuation depth


def review(cycles):
    return dict(
        states={
            arm: "unloaded" if c.get("end") is not None else "loading"
            for arm, c in cycles.items()
        }
    )


def inspection_arms(active, unloaded, actions, goals):
    """Share the exact no-repeat arm set with public motion feedback."""
    if not unloaded:
        return set()
    return (
        set(unloaded)
        | (set(actions) - set(active))
        | {arm for arm, goal in goals.items() if goal == "press" and arm not in active}
    )


def positions(packet, response, arm):
    """The exact selected prefix, using the existing world-offset interpolation."""
    mode = response["mode"]
    if mode == "eef":
        return [response["target"][arm]["position"]]
    proposal = packet.get("system0_proposal") or {}
    trajectory = proposal.get("eef_trajectory")
    if trajectory is None:
        raise ControllerContractError(
            "Press phase guard needs the exact host candidate"
        )
    steps = response["steps"]
    values = [list(row[arm]["position"]) for row in trajectory[:steps]]
    if mode == "edit":
        dp = response["edit"][arm]["delta_position"]
        for index, value in enumerate(values):
            for axis in range(3):
                value[axis] += (index + 1) / steps * dp[axis]
    return values


def retry_sources(cycles, actions):
    result = {}
    for arm, phase in actions.items():
        if phase != "retry_failed":
            continue
        if arm in cycles and cycles[arm].get("end") is not None:
            source = arm
        elif (
            arm not in cycles
            and len(cycles) == 1
            and next(iter(cycles.values())).get("end") is not None
        ):
            source = next(iter(cycles))
        else:
            raise ValueError(
                "A failed-attempt retry requires an actual unloaded attempt on the cited arm, or an unambiguous arm change"
            )
        if source in result.values():
            raise ValueError("An unloaded attempt cannot authorize two retries")
        result[arm] = source
    return result


def validate(cycles, packet, response):
    frames = directions(packet)
    actions = response.get("press_actions")
    if isinstance(actions, dict) and not actions:
        raise ValueError(
            "Use null for preparation, or declare at least one actual press arm"
        )
    if actions is None:
        actions = {}
    if (
        not isinstance(actions, dict)
        or set(actions) - {"left", "right"}
        or any(
            v not in ("load", "unload", "inspect", "retry_failed")
            for v in actions.values()
        )
    ):
        raise ValueError(
            "Press actions must declare actual arms and current phases, or be null"
        )
    unresolved = {a for a, c in cycles.items() if c.get("end") is not None}
    # Effect judgment and approval of this same stroke are distinct. Neither
    # an uncertain continuation nor confirmation permits a new downstroke.
    # Confirmation concerns the observed effect, not the sign of the next
    # commanded step. Tracking lag can leave residual loading before a command
    # reversal. Permit that SAME loaded stroke, with the usual no-reload guard
    # after retreat; never exempt an already unloaded attempt.
    low = (packet.get("press_review") or {}).get("low_point") or {}
    visual = (
        {i["arm"] for i in low.get("occurrences", [])}
        if response.get("press_low_decision") in ("visual_confirmed", "policy_continue")
        else set()
    )
    visual -= unresolved
    retry = retry_sources(cycles, actions)
    from .press_policy_continuation import approved

    policy = approved(cycles, packet, response)
    policy_loads = (
        {arm for arm, phase in actions.items() if phase == "load"} if policy else set()
    )
    if retry:
        if (
            packet["owner"] == "system0"
            and response.get("assessment", {}).get("execution_status") != "failed"
        ):
            raise ValueError(
                "Another press requires evidenced failed execution; uncertainty is not failure"
            )
    if unresolved:
        if any(
            p == "load"
            and (a in unresolved or a not in cycles)
            and a not in policy_loads
            for a, p in actions.items()
        ):
            raise ValueError(
                "Resolve the unloaded press outcome before another loading attempt"
            )
        # Do not bypass the phase declaration by labeling a fresh downstroke as
        # inspection, preparation or a lateral correction. Either arm may act.
        # Only the reviewed pressing interaction is constrained. Independent
        # held-object transport/release keeps its own intent and outcome rules.
        arms = inspection_arms(
            cycles,
            unresolved,
            actions,
            (packet.get("mixed_control") or {}).get("goals", {}),
        )
        # An aligned exact policy prefix may resume an explicitly declared
        # load with an unverified old effect. A cue arm without an actual
        # attempt must not force unrelated policy preparation upward.
        exempt = policy_loads | (arms - set(cycles) if policy else set())
        for arm in arms - set(retry) - set(retry.values()) - exempt:
            z = coordinate(packet["current_eef"][arm]["position"], arm, frames)
            if any(
                coordinate(p, arm, frames) < z - UNLOAD_M
                for p in positions(packet, response, arm)
            ):
                raise ValueError(
                    "Unresolved unloaded press permits observation, not another descent; cite a proven failed attempt to retry"
                )
    for arm, phase in actions.items():
        if phase == "unload" and arm not in cycles:
            raise ValueError(
                "Unloading requires an actual loading attempt on the cited arm"
            )
        if arm in cycles and (phase in ("unload", "inspect") or arm in visual):
            peak = coordinate(packet["current_eef"][arm]["position"], arm, frames)
            low = cycles[arm]["low_z"]
            unloading = phase == "inspect" or cycles[arm].get("end") is not None
            for point in positions(packet, response, arm):
                if (
                    phase == "unload"
                    and arm not in visual
                    and coordinate(point, arm, frames) < cycles[arm]["low_z"] - UNLOAD_M
                ):
                    raise ValueError(
                        "A substantial remaining downstroke is loading, not an unloading prefix"
                    )
                if unloading and coordinate(point, arm, frames) < peak - UNLOAD_M:
                    raise ValueError(
                        "Select the revealing unload prefix before any renewed descent"
                    )
                low = min(low, coordinate(point, arm, frames))
                if coordinate(point, arm, frames) - low >= UNLOAD_M:
                    unloading = True
                peak = (
                    max(peak, coordinate(point, arm, frames))
                    if unloading
                    else coordinate(point, arm, frames)
                )
    return deepcopy(actions)


def prefix_limit(cycles, packet, response):
    """Read-only bound for an explicitly described approval and phase choice.

    This is not an approval, and never applies to an edited or EEF trajectory.
    Reuse the execution guard instead of a second motion-threshold algorithm.
    """
    if response["mode"] != "approve":
        raise ValueError("A policy prefix limit requires an unedited approval")
    proposal = packet.get("system0_proposal") or {}
    trajectory = proposal.get("eef_trajectory") or []
    limit = min(
        32,
        packet.get("remaining_steps", 32),
        len(trajectory),
        proposal.get("execution_limit", 32),
        (packet.get("mixed_control") or {}).get("policy_execution_limit", 32),
        (packet.get("prefix_review_contract") or {}).get("maximum_steps", 32),
    )
    for steps in range(1, limit + 1):
        try:
            validate(cycles, packet, dict(response, steps=steps))
        except ValueError:
            return steps - 1
    return limit


def withdrawal_prefix(cycles, packet):
    """Expose the guard for the stated withdrawal, without certifying the effect."""
    receipt = (packet.get("press_review") or {}).get("confirmed_press")
    if (
        packet.get("owner") != "system0"
        or not cycles
        or not packet.get("system0_proposal")
        or (receipt or {}).get("retreated")
    ):
        return None
    if receipt:
        actions = {
            arm: "unload" if c.get("end") is None else "inspect"
            for arm, c in cycles.items()
        }
    elif (
        len(cycles) == 1
        and "approve" in packet.get("allowed_decisions", ())
        and not (packet.get("press_review") or {}).get("low_point")
    ):
        actions = {next(iter(cycles)): "unload"}
    else:
        return None
    response = dict(
        mode="approve",
        press_actions=actions,
        assessment=dict(execution_status="progressing", intent_status="aligned"),
    )
    return dict(
        press_actions=actions, maximum_steps=prefix_limit(cycles, packet, response)
    )


def observe(cycles, context, row, frames=None):
    """Intent starts an attempt only on its first actual ACK, never on dispatch."""
    actions = context.get("actions", {}) if context else {}
    if context and not context.get("acknowledged"):
        retries = retry_sources(cycles, actions)
        if retries:
            context["acknowledged_retries"] = {
                arm: dict(source=source, attempt=deepcopy(cycles[source]))
                for arm, source in retries.items()
            }
        for source in retries.values():
            del cycles[source]
        retired = context.get("policy_reloads") or {}
        for arm in retired:
            del cycles[arm]
        if retired:
            context["acknowledged_policy_reloads"] = deepcopy(retired)
        context["acknowledged"] = True
    for arm, phase in actions.items():
        if phase in ("load", "retry_failed") and arm not in cycles:
            cycles[arm] = dict(
                start=row["before_step_id"],
                low=row["before_step_id"],
                low_z=coordinate(row["before_eef"][arm]["position"], arm, frames),
                end=None,
            )
    for arm, cycle in cycles.items():
        phase = actions.get(arm)
        if cycle.get("end") is not None:
            # Retain the endpoint of the actual revealing segment. The first
            # small rise establishes phase, but can precede full target rebound.
            # Later alignment/inspection must not replace this paired view.
            if phase == "unload" or arm in (context or {}).get("unloading_arms", ()):
                cycle["after"] = row["after_step_id"]
            continue
        if phase in ("unload", "inspect") and cycle["low"] > cycle["start"]:
            cycle["unloading"] = True
        elif phase == "load":
            cycle.pop("unloading", None)
        z = coordinate(row["after_eef"][arm]["position"], arm, frames)
        if z < cycle["low_z"] and not cycle.get("unloading"):
            cycle.update(low=row["after_step_id"], low_z=z)
        if (
            cycle["low"] > cycle["start"]
            and actions.get(arm) in ("unload", "inspect")
            and z - cycle["low_z"] >= UNLOAD_M
        ):
            cycle["end"] = row["after_step_id"]
            cycle["after"] = row["after_step_id"]
            context.setdefault("unloading_arms", []).append(arm)


def finish_segment(cycles, records, current_step, frames=None):
    """A declared load ending in actual retreat also closes its physical attempt.

    Intermediate preparation jitter in a prefix that ends loaded does not do so.
    Every completed attempt keeps its original low/unload landmarks.
    """
    if not records:
        return
    latest = records[-1]
    if latest["after_step_id"] != current_step:
        return
    for arm, cycle in cycles.items():
        if cycle.get("end") is not None:
            continue
        if (
            cycle["low"] > cycle["start"]
            and coordinate(latest["after_eef"][arm]["position"], arm, frames)
            - cycle["low_z"]
            >= UNLOAD_M
        ):
            cycle["end"] = next(
                r["after_step_id"]
                for r in records
                if cycle["low"] < r["after_step_id"] <= current_step
                and coordinate(r["after_eef"][arm]["position"], arm, frames)
                - cycle["low_z"]
                >= UNLOAD_M
            )
            cycle["after"] = current_step


def stroke(records, current_step, cycles, frames=None):
    from .press_evidence import actual_samples, LANDMARK_TRAVEL_M

    candidates = []
    for arm, cycle in cycles.items():
        samples = actual_samples(records, cycle["start"], current_step, arm)
        by_ack = {s["ack"]: s for s in samples}
        low = by_ack.get(cycle["low"])
        after = by_ack.get(cycle.get("after") or cycle.get("end") or current_step)
        if low is None or after is None:
            raise ControllerContractError(
                "Press attempt landmarks must exist in actual history"
            )
        before = next(
            (
                s
                for s in reversed(samples)
                if s["ack"] < low["ack"]
                and coordinate(s["pose"]["position"], arm, frames) - cycle["low_z"]
                >= LANDMARK_TRAVEL_M
            ),
            samples[0],
        )
        candidates.append(
            dict(
                arm=arm,
                samples=[before, low, after],
                reference=cycle.get("provenance", "reviewed_load"),
                returned=cycle.get("end") is not None,
                start=cycle["start"],
            )
        )
    return max(candidates, key=lambda s: s["start"]) if candidates else None
