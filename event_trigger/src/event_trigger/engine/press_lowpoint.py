"""One explicit review before retreat, with occurrence-bound reusable receipts.

Own motion locates a review; it never detects a button. A reviewed loading
target may confirm the operator's press objective only after measured execution.
This confirmation is distinct from visual displacement and from native scoring.
"""

from copy import deepcopy
from .interaction_geometry import coordinate, directions, lateral_distance, shifted
import math


def schema():
    return dict(
        type="string",
        enum=["visual_confirmed", "policy_continue", "deepen", "preparation"],
        description="At the current loaded low: visual_confirmed records an adequately depressed target visible against its support in the current loaded frame, independently of approve/edit/EEF; "
        "the exact selected motion may finish the same loading stroke and retreat, but cannot start another press. "
        "deepen selects a sufficient EEF target along the bound loading direction before retreat, including when visible displacement "
        "seems insufficient, then resumes fresh policy execution until an independent event without a confirmation turn; "
        "policy_continue approves an aligned exact policy prefix while retaining the assessed old outcome; "
        "no visual actuation receipt or successor commit is added, including when the earlier execution failed. "
        "preparation records an approach without claiming a press. Successful confirmed corrections resume sparse policy execution; "
        "an explicit approve prefix retains its observation endpoint unless an offered after_press_successor is selected.",
    )


def identity(session):
    return dict(
        goal=list(session._operation_goal()),
        owner_epoch=session.owner_epoch,
        instance_id=session._condition_summary().get("instance_id"),
    )


def _profile(session):
    profile = session._press_profile or {}
    return profile if profile.get("goal") == session._operation_goal() else {}


def window(session):
    value = _profile(session).get("low_review")
    return value if value and value["identity"] == identity(session) else None


def _localized(session, item):
    """Reject transfer/rotation turns; these bounds locate motion, not success."""
    from .press_evidence import LANDMARK_TRAVEL_M

    if item["excursion_m"] < LANDMARK_TRAVEL_M:
        return False
    arm = item["arm"]
    rows = [
        r
        for r in session._experience
        if item["start_ack"] < r["after_step_id"] <= item["at_ack"]
    ]
    if not rows:
        return False
    poses = [rows[0]["before_eef"][arm], *[r["after_eef"][arm] for r in rows]]
    end = poses[-1]
    lateral = max(
        lateral_distance(p["position"], end["position"], arm, directions(session))
        for p in poses
    )
    rotation = max(
        2
        * math.acos(
            min(
                1.0,
                abs(
                    sum(
                        a * b
                        for a, b in zip(p["quaternion_wxyz"], end["quaternion_wxyz"])
                    )
                ),
            )
        )
        for p in poses
    )
    return lateral <= max(0.003, item["excursion_m"] * 0.25) and rotation <= 0.15


def candidates(session):
    from .press_routine import enabled
    from .press_stroke import due

    if not enabled(session) or session.owner != "system0":
        return []
    profile = _profile(session)
    if (
        not profile
        or profile.get("outcome_verified")
        or profile.get("low_confirmation")
    ):
        return []
    scope = session._mixed_grasp_scope()
    if scope and any(g == "release" for g in scope["goals"].values()):
        return []
    from .release_cue import release_cues

    pending = list(session.model.pending_actions)[
        : min(32, max(0, int(session.task.step_lim - session.task.take_action_cnt)))
    ]
    if release_cues(
        pending,
        session._grippers(),
        session._acquired_grasp_arms,
        session._chunk_serial,
    ):
        return []
    reviewed = profile.get("low_reviews", [])
    acquiring = {
        cue["arm"] for cues in session._acquisition_cues().values() for cue in cues
    }
    found = []
    # A declared press stage can have a mistaken provisional arm. Both arms'
    # actual localized loading is eligible; robot motion locates, not confirms.
    if not profile.get("arms"):
        return []
    for item in due(session, arms=("left", "right")):
        if item["arm"] in acquiring and item["arm"] not in profile["arms"]:
            continue
        if (
            scope
            and scope["goals"].get(item["arm"]) == "acquire"
            and item["arm"] not in scope.get("press_motion", {})
        ):
            continue
        if not _localized(session, item) or item["arm"] in session._acquired_grasp_arms:
            continue
        # A deeper target or tiny vertical jitter in one loaded stroke does
        # not create another model event. A real retreat separates strokes.
        prior = [r for r in reviewed if r["arm"] == item["arm"]]
        if any(r["start_ack"] == item["start_ack"] for r in prior):
            continue
        if prior:
            last = prior[-1]
            z = last["low_z"]
            retired = any(
                r["after_step_id"] > last["at_ack"]
                and coordinate(
                    r["after_eef"][item["arm"]]["position"],
                    item["arm"],
                    directions(session),
                )
                - z
                >= 0.002
                for r in session._experience
            )
            if not retired:
                continue
            if last.get("decision") == "preparation" and item["low_z"] >= z - 0.002:
                continue
        found.append(item)
    return found


def event(session):
    items = candidates(session)
    if not items:
        return None
    from .press_routine import reconcile_arms

    reconcile_arms(session, items)
    goal = session._condition_summary()
    scope = session._mixed_grasp_scope()
    if scope is None:
        declared = sorted(session._press_arms())
        scope = session._mixed_grasp = dict(
            owner_epoch=session.owner_epoch,
            **{k: goal[k] for k in ("instance_id", "committed_idx", "current_subtask")},
            entry_step_id=session._press_profile["entry_step_id"],
            arms=declared,
            goals={arm: "press" for arm in declared},
        )
    scope["stage_outcome_review"] = True
    for item in items:
        arm = item["arm"]
        # An unexpected arm remains visible in this review, but motion alone
        # cannot create a press obligation. The existing actor judgment binds it.
        if arm not in session._press_arms():
            continue
        # An earlier acquisition remains an obligation even after its closing
        # cue has left the candidate. The separate motion record carries press.
        scope["goals"].setdefault(arm, "press")
        scope.setdefault("press_motion", {})[arm] = dict(
            anchor_z=item["low_z"], descended=True, retreated=False
        )
    scope["arms"] = sorted(scope["goals"])
    acquisition = session._acquisition_cues()
    for rows in acquisition.values():
        for cue in rows:
            # A loaded press and an independent acquisition share one review.
            # Their outcomes remain separate, including on the same arm.
            scope["goals"][cue["arm"]] = "acquire"
    scope["arms"] = sorted(scope["goals"])
    return dict(
        type="PRESS_LOW_POINT_REVIEW",
        layer="ACTION",
        blocking=True,
        evidence=dict(
            trigger="localized_press_before_first_ascent",
            occurrences=items,
            before_first_upward_command=True,
            object_effect_inferred=False,
            **{k: v for k, v in acquisition.items() if v},
        ),
    )


def visual_prefix_limit(session, packet):
    """Reuse the actual phase guard to expose its exact prefix boundary once."""
    from .press_cycles import prefix_limit

    low = packet["press_review"]["low_point"]
    arms = {i["arm"]: "load" for i in low["occurrences"]}
    response = dict(
        mode="approve",
        press_low_decision="visual_confirmed",
        press_actions=arms,
        assessment=dict(execution_status="progressing", intent_status="aligned"),
    )
    cycles = _reviewed_cycles(session._press_cycles(), low["occurrences"])
    return prefix_limit(cycles, packet, response)


def attach(session, packet):
    if packet.get("rollout_finished") or session.owner != "system0":
        return
    items = candidates(session)
    current = window(session)
    if items:
        current = dict(
            identity=identity(session),
            request_id=packet["request_id"],
            at_ack=packet["step_id"],
            items=items,
            status="awaiting_decision",
        )
        session._press_profile["low_review"] = current
    if (
        current
        and current["status"] in ("awaiting_decision", "loading_failed")
        and _retreated(
            session, current["at_ack"], {i["arm"]: i["low_z"] for i in current["items"]}
        )
    ):
        # A missed/failed judgment cannot keep an already lifted arm trapped in
        # the loaded-only schema. Ordinary outcome/semantic review still has to
        # establish the effect; actual retreat alone never confirms it.
        current.update(status="retreated_unresolved", retreat_executed=True)
        packet.get("press_review", {}).pop("low_point", None)
    if current and current["status"] in ("awaiting_decision", "loading_failed"):
        current["request_id"] = packet["request_id"]
        review = packet.setdefault("press_review", {})
        review["low_point"] = dict(
            at_ack=current["at_ack"],
            occurrences=deepcopy(current["items"]),
            status=current["status"],
            retreat_executed=False,
            rule="Check this contact against the housing. For an aligned stroke with uncertain depth, use policy_continue through natural withdrawal. "
            "A raised or obscured cap at this ACK alone cannot establish a missed earlier depression. Correct a visible gap before lift. "
            "An exact prefix that still supplies useful loading can continue.",
        )
        review["low_point"]["visual_prefix_steps_max"] = visual_prefix_limit(
            session, packet
        )
        from .press_transaction import offered as after_motion_proposal

        successor = after_motion_proposal(session)
        if successor is not None and successor == packet.get("pending_transition"):
            review["low_point"]["after_motion_successor_id"] = successor["proposal_id"]
        if current.get("loading_plan"):
            review["low_point"]["loading_plan"] = deepcopy(current["loading_plan"])
            if current.get("loading_feedback"):
                review["low_point"]["loading_feedback"] = deepcopy(
                    current["loading_feedback"]
                )
        # This current low must not be replaced with an earlier finished stroke.
        item = current["items"][0]
        from .press_evidence import actual_samples, compact_stroke

        samples = actual_samples(
            session._experience, item["start_ack"], packet["step_id"], item["arm"]
        )
        by_ack = {s["ack"]: s for s in samples}
        before = next(
            (
                s
                for s in reversed(samples)
                if s["ack"] < item["low_ack"]
                and coordinate(s["pose"]["position"], item["arm"], directions(session))
                - item["low_z"]
                >= 0.01
            ),
            samples[0],
        )
        packet.setdefault("mixed_control", {})["press_stroke"] = compact_stroke(
            dict(
                arm=item["arm"],
                samples=[before, by_ack[item["low_ack"]], by_ack[item["low_ack"]]],
                start_ack=item["start_ack"],
                reference="current_pre_ascent_low",
            ),
            directions(session),
        )
        packet["allowed_decisions"] = [
            m
            for m in packet["allowed_decisions"]
            if m
            not in (
                "keep_system0",
                "accept_transition",
                "accept_policy_transition",
                "complete_subtask",
                "verify_completion",
            )
        ]
        for mode in ("approve", "eef"):
            if mode not in packet["allowed_decisions"]:
                packet["allowed_decisions"].append(mode)
        packet.get("press_execution_profile", {}).pop("continue_current_press", None)
    receipt = confirmed(session)
    if receipt:
        packet.setdefault("press_review", {})["confirmed_press"] = deepcopy(receipt)
        if receipt["retreated"]:
            packet.get("mixed_control", {}).pop("press_stroke", None)
            packet["allowed_decisions"] = [
                m
                for m in packet["allowed_decisions"]
                if m != "accept_policy_transition"
            ]
    if "press_review" in packet:
        from .press_cycles import withdrawal_prefix

        withdrawal = withdrawal_prefix(session._press_cycles(), packet)
        if withdrawal is not None:
            packet["press_review"]["withdrawal_prefix"] = withdrawal
        else:
            packet["press_review"].pop("withdrawal_prefix", None)


def validate(session, response):
    choice = response.get("press_low_decision")
    low = (session.packet.get("press_review") or {}).get("low_point")
    required = bool(low) and response.get("mode") in ("approve", "edit", "eef")
    if required != (choice is not None):
        raise ValueError(
            "press_low_decision is required for every current low-point approve/edit/EEF"
        )
    if not required:
        return False
    from .press_routine import enabled

    if not enabled(session) or session.owner != "system0":
        raise ValueError(
            "Loaded deepening requires the current declared press operation"
        )
    current = window(session)
    if (
        not current
        or current["request_id"] != response["request_id"]
        or response["request_id"] != session.request_id
    ):
        raise ValueError(
            "Low-point judgment must bind the current request and occurrence"
        )
    if choice not in schema()["enum"]:
        raise ValueError("Unknown low-point judgment")
    if choice == "policy_continue":
        assessment = response.get("assessment") or {}
        if (
            response["mode"] != "approve"
            or assessment.get("intent_status") != "aligned"
        ):
            raise ValueError(
                "Policy continuation permits only an aligned exact policy approval"
            )
        if any(
            key in response
            for key in (
                "after_press_successor",
                "interaction_outcome",
                "press_actuation_steps",
                "press_retreat",
            )
        ):
            raise ValueError(
                "Unverified continuation cannot confirm an effect or commit a successor"
            )
        arms = {i["arm"] for i in current["items"]}
        if any(
            (response.get("press_actions") or {}).get(arm)
            not in ("load", "unload", "inspect")
            for arm in arms
        ):
            raise ValueError(
                "Unverified continuation must retain the current same-stroke motion phase"
            )
    if choice != "deepen":
        if choice == "visual_confirmed":
            if response["assessment"]["execution_status"] not in (
                "progressing",
                "recovered",
            ):
                raise ValueError(
                    "Visual confirmation requires an observed successful effect"
                )
            if any(
                (response.get("press_actions") or {}).get(i["arm"])
                not in ("load", "unload", "inspect")
                for i in current["items"]
            ):
                raise ValueError(
                    "Visual confirmation preserves the current stroke; declare its actual motion phase"
                )
        return False
    if response["mode"] != "eef":
        raise ValueError("Deepening requires an explicit guarded EEF loading target")
    arms = {i["arm"] for i in current["items"]}
    if response.get("press_actions") != {a: "load" for a in arms}:
        raise ValueError(
            "Deepen the current loaded arms without a new retry or upward phase"
        )
    measured = session._eef_summary()
    for arm in ("left", "right"):
        target = response["target"][arm]
        before = measured[arm]
        if (
            lateral_distance(
                target["position"], before["position"], arm, directions(session)
            )
            > 1e-5
            or abs(
                abs(
                    sum(
                        a * b
                        for a, b in zip(
                            target["quaternion_wxyz"], before["quaternion_wxyz"]
                        )
                    )
                )
                - 1
            )
            > 1e-6
            or target["gripper_closed"]
            != bool(session._grippers()[0 if arm == "left" else 1] < 0.5)
        ):
            raise ValueError(
                "Loaded deepening preserves lateral position, orientation and current gripper commands"
            )
        dz = coordinate(before["position"], arm, directions(session)) - coordinate(
            target["position"], arm, directions(session)
        )
        if (arm in arms and not 0 < dz <= 0.05) or (arm not in arms and abs(dz) > 1e-5):
            raise ValueError(
                "Deepening must lower only the current pressing arm within local bounds"
            )
    return True


def _reviewed_cycles(cycles, items):
    """Retain actual landmarks when the actor identifies a candidate as loading."""
    cycles = deepcopy(cycles)
    for item in items:
        cycles.setdefault(
            item["arm"],
            dict(
                start=item["start_ack"],
                low=item["low_ack"],
                low_z=item["low_z"],
                end=None,
                provenance="actor_reviewed_policy_load",
            ),
        )
    return cycles


def bind(session, response):
    validate(session, response)
    choice = response.get("press_low_decision")
    if choice is None:
        return
    current = window(session)
    if choice == "deepen":
        bind_loading_plan(session, current, response)
    current.update(
        status="reviewed",
        decision=choice,
        assessment=deepcopy(response["assessment"]),
        before_eef=deepcopy(session._eef_summary()),
        target=deepcopy(response.get("target")),
    )
    session._press_profile.setdefault("low_reviews", []).extend(
        dict(i, decision=choice) for i in current["items"]
    )
    if choice in ("visual_confirmed", "policy_continue", "deepen"):
        session._press_profile["cycles"] = _reviewed_cycles(
            session._press_cycles(), current["items"]
        )
        scope = session._mixed_grasp_scope()
        for item in current["items"]:
            arm = item["arm"]
            # Keep independent acquisition/release even on this same arm.
            scope["goals"].setdefault(arm, "press")
            scope.setdefault("press_motion", {})[arm] = dict(
                anchor_z=item["low_z"], descended=True, retreated=False
            )
        scope["arms"] = sorted(scope["goals"])
    if choice == "visual_confirmed":
        _confirm(session, current, "visual_displacement", current["at_ack"])


def _confirm(session, current, basis, ack):
    from event_trigger.policy_agent.robodojo.io import ControllerContractError

    actual = next(
        (r for r in reversed(session._experience) if r["after_step_id"] == ack), None
    )
    if actual is None:
        raise ControllerContractError(
            "A press confirmation must reference its actual effect ACK"
        )
    session._press_profile["low_confirmation"] = dict(
        identity=identity(session),
        basis=basis,
        effect_ack=ack,
        arms=sorted(i["arm"] for i in current["items"]),
        low_z={
            i["arm"]: coordinate(
                actual["after_eef"][i["arm"]]["position"], i["arm"], directions(session)
            )
            for i in current["items"]
        },
        native_success_inferred=False,
    )
    if directions(session):
        session._press_profile["low_confirmation"]["loading_directions"] = deepcopy(
            directions(session)
        )
    current["status"] = "confirmed"


def loading_result(session, response):
    """Called at the last loading ACK, BEFORE a bundled retreat/publication."""
    if response.get("press_low_decision") != "deepen":
        return True
    current = window(session)
    if not current:
        raise ValueError("Loading receipt lost its occurrence binding")
    now = session._eef_summary()
    reached = True
    errors = {}
    for item in current["items"]:
        arm = item["arm"]
        target = response["target"][arm]["position"]
        plan = current["loading_plan"]["arms"][arm]
        actual = plan["start_z"] - coordinate(
            now[arm]["position"], arm, directions(session)
        )
        errors[arm] = math.dist(now[arm]["position"], target)
        reached &= (
            errors[arm] <= plan["tolerance_m"] and actual >= plan["minimum_descent_m"]
        )
    last = session._experience[-1] if session._experience else {}
    reached &= last.get("after_step_id", 0) > current["at_ack"]
    previous = current.get("loading_feedback")
    current["loading_feedback"] = dict(
        at_ack=int(session.task.take_action_cnt),
        reached=bool(reached),
        endpoint_errors_m=errors,
        no_progress_since_previous_attempt=bool(
            previous
            and all(
                errors[a] >= previous["endpoint_errors_m"].get(a, float("inf")) - 0.0001
                for a in errors
            )
        ),
    )
    if reached:
        _confirm(
            session,
            current,
            "reviewed_loading_execution",
            int(session.task.take_action_cnt),
        )
    else:
        current["status"] = "loading_failed"
    return bool(reached)


def correction_finished(session, response, segment):
    if response.get("press_low_decision") != "deepen":
        return
    current = window(session)
    if current and current["status"] == "reviewed":
        if (
            (segment.get("controller_status") or {}).get("tracking_ok")
            and segment["executed_steps"] == response["steps"]
            and not response.get("press_retreat")
        ):
            loading_result(session, response)
        else:
            current["status"] = "loading_failed"


def _retreated(session, ack, low_z, frames=None):
    frames = directions(session) if frames is None else frames
    return all(
        any(
            r["after_step_id"] > ack
            and coordinate(r["after_eef"][arm]["position"], arm, frames) - z >= 0.002
            for r in session._experience
        )
        for arm, z in low_z.items()
    )


def confirmed(session):
    receipt = _profile(session).get("low_confirmation")
    if not receipt:
        saved = getattr(session, "_press_completion_receipt", None)
        receipt = saved if saved and saved["identity"] == identity(session) else None
    if not receipt or receipt["identity"] != identity(session):
        return None
    out = deepcopy(receipt)
    out["retreated"] = _retreated(
        session,
        receipt["effect_ack"],
        receipt["low_z"],
        receipt.get("loading_directions", {}),
    )
    return out


def may_resume(session, response, segment):
    return bool(
        response.get("press_low_decision") in ("deepen", "visual_confirmed")
        and confirmed(session)
        and segment["executed_steps"] == response["steps"]
        and (segment.get("controller_status") or {}).get("tracking_ok")
    )


def rearm_successor_after_loading(session):
    binding = getattr(session, "_press_continuation", None)
    if (
        not binding
        or not binding.get("after_reviewed_loading")
        or binding.get("successor_rearmed")
    ):
        return
    receipt = confirmed(session)
    pending = session._pending_transition()
    if receipt and receipt["retreated"] and pending:
        session._announced_transition_ids.discard(str(pending["proposal_id"]))
        binding["successor_rearmed"] = True


def resume(session, response):
    """Continue the same approved occurrence, with no new model/decision record."""
    from .press_continuation import _identity

    receipt = confirmed(session)
    if (
        not receipt
        or session.owner != "system0"
        or response["request_id"] != session.request_id
        or response["request_id"] not in session._resolved_request_ids
    ):
        raise ValueError(
            "Only the just-executed confirmed press correction may resume policy"
        )
    session._press_profile["routine_manual"] = False
    session._press_action_context = None
    session._active_action_review = None
    session._grasp_continuation = None
    session._contact_review_after_prefix = False
    session._hybrid_active = False
    session._next_event = None
    session._press_continuation = dict(
        _identity(session),
        start_ack=int(session.task.take_action_cnt),
        request_id=response["request_id"],
        after_reviewed_loading=True,
    )
    public = dict(
        mode="resume_system0_after_reviewed_loading",
        request_id=response["request_id"],
        reason="Continuation authorized by the completed confirmed press correction; no new model judgment.",
    )
    try:
        return session._record_policy_segment(
            "SYSTEM0_POLICY",
            public,
            lambda: session._run_system0_interval(
                reason=public["reason"], prior=deepcopy(session.current_event)
            ),
        )
    finally:
        session._press_continuation = None


def materialize_target(session, response):
    """Resolve actor-selected loading shorthand, never select a depth for it."""
    target = response.get("target")
    if not isinstance(target, dict) or set(target) not in (
        {"down_m"},
        {"continue_loading"},
    ):
        return
    current = window(session)
    if (
        response.get("mode") != "eef"
        or response.get("press_low_decision") != "deepen"
        or not current
        or current["request_id"] != response.get("request_id")
        or not (session.packet.get("press_review") or {}).get("low_point")
    ):
        raise ValueError(
            "Loading shorthand requires the current low-point deepening review"
        )
    positions = {
        a: {k: deepcopy(v[k]) for k in ("position", "quaternion_wxyz")}
        for a, v in session._eef_summary().items()
    }
    arms = {i["arm"] for i in current["items"]}
    if "down_m" in target:
        distance = target["down_m"]
        if (
            type(distance) not in (int, float)
            or not math.isfinite(distance)
            or not 0 < distance <= 0.05
        ):
            raise ValueError(
                "Explicit loading depth must be finite and within 0..0.05 m"
            )
        for arm in arms:
            positions[arm]["position"] = shifted(
                positions[arm]["position"], distance, arm, directions(session)
            )
    else:
        plan = current.get("loading_plan")
        if not plan or target["continue_loading"] != plan["plan_id"]:
            raise ValueError("Continuation must name the current original loading plan")
        for arm in arms:
            positions[arm]["position"] = shifted(
                positions[arm]["position"],
                coordinate(positions[arm]["position"], arm, directions(session))
                - plan["arms"][arm]["target_z"],
                arm,
                directions(session),
            )
    for index, arm in enumerate(("left", "right")):
        positions[arm]["gripper_closed"] = bool(session._grippers()[index] < 0.5)
    response["target"] = positions


def bind_loading_plan(session, current, response):
    arms = {i["arm"] for i in current["items"]}
    old = current.get("loading_plan")
    if (
        old
        and set(old["arms"]) == arms
        and all(
            abs(
                old["arms"][a]["target_z"]
                - coordinate(response["target"][a]["position"], a, directions(session))
            )
            <= 1e-6
            for a in arms
        )
    ):
        return  # Same-stroke continuation never tightens tolerance from the residual error.
    now = session._eef_summary()
    current.pop("loading_feedback", None)
    current["loading_plan"] = dict(
        plan_id=response["request_id"],
        arms={
            a: dict(
                start_z=coordinate(now[a]["position"], a, directions(session)),
                target_z=coordinate(
                    response["target"][a]["position"], a, directions(session)
                ),
                tolerance_m=min(
                    0.002,
                    0.2
                    * (
                        coordinate(now[a]["position"], a, directions(session))
                        - coordinate(
                            response["target"][a]["position"], a, directions(session)
                        )
                    ),
                ),
                minimum_descent_m=0.8
                * (
                    coordinate(now[a]["position"], a, directions(session))
                    - coordinate(
                        response["target"][a]["position"], a, directions(session)
                    )
                ),
            )
            for a in arms
        },
    )


def endpoint_requirement(session, response, index):
    if response.get("press_low_decision") != "deepen":
        return None
    if (
        response.get("press_retreat")
        and index >= response["press_retreat"]["load_steps"]
    ):
        return None
    current = window(session)
    return {
        arm: dict(
            position=deepcopy(response["target"][arm]["position"]),
            tolerance_m=value["tolerance_m"],
        )
        for arm, value in current["loading_plan"]["arms"].items()
    }
