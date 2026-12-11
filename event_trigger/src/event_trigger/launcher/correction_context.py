"""Public zero-action rejection context and measured press motion constraints."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from event_trigger.engine.interaction_geometry import coordinate, directions, direction


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _identity(packet):
    proposal = packet.get("system0_proposal") or {}
    return [
        packet.get("request_id"),
        packet.get("step_id"),
        packet.get("owner"),
        packet.get("semantic_version"),
        packet.get("memory_version"),
        (packet.get("system05") or {}).get("instance_id"),
        proposal.get("proposal_id"),
        proposal.get("action_sha256"),
    ]


def correction_context(root, event, active, packet):
    """Bind a native correction to its original worker and rejected judgment.

    A relayed model judgment is not an accepted native operation. Only the
    owning host's confirmed rejected_before_execution/zero-action record can
    open this path; unknown dispatch and host contract errors cannot.
    """
    if not packet.get("validation_correction"):
        return None
    root = Path(root)
    if (
        not active
        or not active.get("accepted_event_ids")
        or not active.get("thread_id")
    ):
        raise ValueError("Native correction has no original submitted worker")
    previous = active["accepted_event_ids"][-1]
    folder = root / "delegation/events" / previous
    prior = _read(root / "events" / previous / "event.json")
    staged = _read(folder / "staged.json")
    prepared = _read(folder / "prepared.json")
    relayed = _read(folder / "relayed.json")
    if (
        _sha(prior["input_path"]) != prior["input_sha256"]
        or _sha(folder / "view.json") != prepared["view_sha256"]
        or relayed["staged_sha256"] != _sha(folder / "staged.json")
        or staged["worker_id"] != active["worker_id"]
        or staged["worker_thread_id"] != active["thread_id"]
        or prepared["thread_id"] != active["thread_id"]
        or staged["event_id"] != previous
        or staged["input_sha256"] != prior["input_sha256"]
        or relayed["coordinator_thread_id"]
        != _read(folder / "assignment.json")["coordinator_thread_id"]
    ):
        raise ValueError("Original correction judgment/recipient binding changed")
    old = _read(folder / "view.json")["input"]
    if (
        _identity(old) != _identity(packet)
        or prior["request_id"] != event["request_id"]
        or prior["step_id"] != event["step_id"]
    ):
        raise ValueError(
            "A correction cannot switch request, physical evidence, candidate or owner"
        )
    for key in ("current_state", "current_eef"):
        if old.get(key) != packet.get(key):
            raise ValueError(
                "Physical evidence changed during an unexecuted correction"
            )
    records = []
    for path in (root / "private/controller").glob("decision_*.json"):
        value = _read(path)
        if value.get("turn_id") == previous:
            records.append(value)
    if len(records) != 1:
        raise ValueError(
            "Native correction needs exactly one owning-host rejection receipt"
        )
    record = records[0]
    if (
        record.get("status") != "rejected_before_execution"
        or record.get("physical_actions") != 0
        or record.get("physical_before", event["step_id"]) != event["step_id"]
        or record.get("physical_after", event["step_id"]) != event["step_id"]
        or record.get("decision", staged["decision"]) != staged["decision"]
    ):
        raise ValueError(
            "Host did not confirm an unchanged zero-action rejection; never replay"
        )
    result = dict(
        previous_event_id=previous,
        request_id=event["request_id"],
        physical_step=event["step_id"],
        physical_actions=0,
        worker_id=active["worker_id"],
        worker_thread_id=active["thread_id"],
        rejected_decision=deepcopy(staged["decision"]),
        error=record["error"],
        native_correction=packet["validation_correction"],
        decision_status="rejected_before_execution_not_confirmed",
        meaning="Correct this same judgment in the original worker. Its proposed outcomes "
        "are not accepted facts. Correct the same unexecuted ticket; all original gates apply.",
    )
    motion = edit_motion_feedback(packet, staged["decision"])
    if motion:
        result["rejected_edit_motion"] = motion
    return result


def edit_motion_feedback(packet, decision):
    """Explain original linear edit interpolation from public robot targets only."""
    frames = directions(packet)
    count = decision.get("steps")
    if decision.get("mode") != "edit" or type(count) is not int or count < 1:
        return None
    proposal = packet.get("system0_proposal") or {}
    trajectory = proposal.get("eef_trajectory")
    table, columns = (
        proposal.get("candidate_full_motion_table"),
        proposal.get("candidate_motion_columns"),
    )
    arms = {}
    for arm, state in (packet.get("press_review") or {}).get("states", {}).items():
        if state != "unloaded":
            continue
        delta = (decision.get("edit") or {}).get(arm, {}).get("delta_position")
        if (
            not isinstance(delta, list)
            or len(delta) != 3
            or not isinstance(delta[2], (int, float))
        ):
            continue
        current = coordinate(
            packet["current_eef"][arm]["position"], arm, directions(packet)
        )
        rounding = 0.0
        if trajectory is not None and len(trajectory) >= count:
            values = [
                coordinate(row[arm]["position"], arm, frames)
                for row in trajectory[:count]
            ]
        elif table is not None and columns and len(table) >= count:
            indexes = [
                columns.index(arm + "_native_EEF_delta_um_" + axis) for axis in "xyz"
            ]
            values = [
                current + coordinate([row[i] * 1e-6 for i in indexes], arm, frames)
                for row in table[:count]
            ]
            rounding = 0.5 * sum(abs(v) for v in direction(arm, frames))
        else:
            continue
        offset = coordinate(delta, arm, frames)
        edited = [z + (i + 1) / count * offset for i, z in enumerate(values)]
        arms[arm] = dict(
            current_eef_z_m=current,
            end_offset_z_mm=offset * 1000,
            first_command_offset_z_mm=offset * 1000 / count,
            first_command_descent_from_current_mm=(current - edited[0]) * 1000,
            target_z_m=edited,
            coordinate_rounding_bound_um=rounding,
        )
    return (
        dict(
            formula="target_i = candidate_i + (i / selected_steps) * delta_position, i=1..selected_steps",
            selected_steps=count,
            arms=arms,
            meaning="Only the final selected command receives the full edit. Check every interpolated target. "
            "Read-only robot arithmetic, not execution, contact or object-outcome evidence.",
        )
        if arms
        else None
    )


def press_constraints(packet):
    """Project public robot motion only; no inference about contact or success."""
    from event_trigger.engine.press_cycles import UNLOAD_M, inspection_arms

    states = (packet.get("press_review") or {}).get("states", {})
    unloaded = {arm for arm, state in states.items() if state == "unloaded"}
    constrained = inspection_arms(
        states, unloaded, {}, (packet.get("mixed_control") or {}).get("goals", {})
    )
    if not constrained:
        return None
    proposal = packet.get("system0_proposal") or {}
    trajectory = proposal.get("eef_trajectory")
    rounding = 0.0
    if trajectory is None:
        table = proposal.get("candidate_full_motion_table")
        columns = proposal.get("candidate_motion_columns")
        if table is None or columns is None:
            return None
        # Native actor input already uses micrometre deltas. Stay within that
        # same public representation; do not ask the actor to discover a file.
        indexes = {
            arm: [columns.index(arm + "_native_EEF_delta_um_" + axis) for axis in "xyz"]
            for arm in constrained
        }
        trajectory = [
            {
                arm: dict(
                    position=[
                        packet["current_eef"][arm]["position"][i] + row[index] * 1e-6
                        for i, index in enumerate(indices)
                    ]
                )
                for arm, indices in indexes.items()
            }
            for row in table
        ]
        rounding = 0.5e-6
    trajectory = trajectory[
        : min(
            len(trajectory),
            proposal.get("execution_limit", len(trajectory)),
            packet.get("remaining_steps", len(trajectory)),
        )
    ]
    result = {}
    base_rounding = rounding
    for arm in sorted(constrained):
        rounding = base_rounding * sum(
            abs(v) for v in direction(arm, directions(packet))
        )
        state = states.get(arm, "reviewed_press_arm_without_attempt")
        current = coordinate(
            packet["current_eef"][arm]["position"], arm, directions(packet)
        )
        peak, limit = current, len(trajectory)
        first_invalid = None
        for n, row in enumerate(trajectory, 1):
            z = coordinate(row[arm]["position"], arm, directions(packet))
            if z - rounding < current - UNLOAD_M or (
                arm in unloaded and z - rounding < peak - UNLOAD_M
            ):
                first_invalid = dict(
                    command=n,
                    descent_from_current_mm=(current - z) * 1000,
                    descent_from_highest_mm=(peak - z) * 1000,
                )
                limit = n - 1
                break
            peak = max(peak, z + rounding)
        result[arm] = dict(
            state=state,
            current_eef_z_m=current,
            coordinate_rounding_bound_um=rounding * 1e6,
            maximum_renewed_descent_mm=UNLOAD_M * 1000,
            maximum_unedited_inspection_prefix=limit,
            first_violating_command=first_invalid,
        )
    if not result:
        return None
    from event_trigger.engine.press_policy_continuation import eligible

    continuation = eligible(packet)
    return dict(
        proposal_id=proposal.get("proposal_id"),
        arms=result,
        maximum_unedited_inspection_prefix=min(
            v["maximum_unedited_inspection_prefix"] for v in result.values()
        ),
        policy_continuation=dict(
            available=continuation,
            maximum_exact_prefix=len(trajectory) if continuation else 0,
            rule="approve only: declare actual load arms, assess progressing preparation or uncertain old effect "
            "and aligned policy intent; "
            "retain unverified history. This does not authorize edit/EEF, a semantic jump or completion.",
        ),
        meaning="Robot-only inspection/correction bound while the old effect remains unresolved; "
        "the overall prefix is the minimum across every constrained arm, including reviewed arms without an executed attempt. "
        "The micrometre-table bound is conservative by its displayed rounding uncertainty; "
        "native unrounded motion remains authoritative. "
        "not proof of contact/effect or approval. Reference is current/highest EEF, "
        "not the previous contact low. A zero inspection maximum does not forbid an offered "
        "aligned exact policy continuation. Do not generate upward/outward correction merely "
        "to satisfy this inspection bound; judge actual intent and preserve outcome uncertainty.",
    )
