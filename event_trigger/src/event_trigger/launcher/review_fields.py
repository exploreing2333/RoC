"""Explicit applicability and exact current-field access for delegated views.

This module projects already public input. It neither changes native decisions
nor interprets robot motion as an object outcome.
"""

from copy import deepcopy


FIELDS = (
    "press_motion_constraints",
    "candidate_motion_columns",
    "candidate_motion_units",
    "press_review",
    "validation_context",
    "eef_control_feedback",
    "current_eef",
    "current_state",
    "system0_proposal",
    "mixed_control",
    "previous_result",
    "system05",
    "pending_transition",
    "supervisor_event",
    "measured_finger_joints_m",
    "accepted_stage_outcomes",
    "new_execution_segments",
)


def press_history_preference(packet):
    """Route to one loading guide from the committed subtask or operation."""
    from event_trigger.press_guidance import source, LOADING_GUIDE

    selected = source(packet)
    if selected is None:
        return None
    return dict(
        evidence_preference="use_delivered_stroke_first",
        evidence_preference_source=selected,
        historical_focus="Use the supplied stroke and RGB. Retrieve a missing past view only "
        "if it could change the current motion or completion decision.",
        loading_guide=LOADING_GUIDE,
    )


def press_field(packet, constraints):
    states = (packet.get("press_review") or {}).get("states", {})
    if constraints is not None:
        return dict(
            status="present",
            applicable=True,
            reason="An unresolved unloaded press arm has a current candidate motion bound.",
            value=constraints,
        )
    if packet.get("system0_proposal") is None:
        return dict(
            status="not_applicable",
            applicable=False,
            reason="This request has no System0 candidate to bound; native EEF/press validation still applies.",
            value=None,
        )
    if any(state == "unloaded" for state in states.values()):
        return dict(
            status="missing",
            applicable=True,
            reason="An unloaded press arm needs candidate motion evidence, but no bound was computed.",
            value=None,
        )
    return dict(
        status="not_applicable",
        applicable=False,
        reason="This bound applies only to unloaded press arms. Current press states: "
        + (str(states) if states else "none")
        + ". This is not missing transport.",
        value=None,
    )


def project(view, packet):
    """Put the current phase first and candidate columns beside their commands."""
    proposal = view["input"].get("system0_proposal")
    native_proposal = packet.get("system0_proposal") or {}
    standing = view.get("standing_context", {})
    if isinstance(proposal, dict):
        for name in ("candidate_motion_columns", "candidate_motion_units"):
            if name in native_proposal:
                proposal[name] = deepcopy(native_proposal[name])
            standing.pop(name, None)
    guide = view.get("presentation_guide")
    if guide:
        view["presentation_guide"] = guide.replace(
            "standing_context.candidate_motion_columns",
            "input.system0_proposal.candidate_motion_columns",
        )
    view["current_review"] = dict(
        request_id=packet.get("request_id"),
        step_id=packet.get("step_id"),
        owner=packet.get("owner"),
        skill=(packet.get("skill_route") or {}).get("skill"),
        stage_instance=(packet.get("system05") or {}).get("instance_id"),
        press_states=deepcopy((packet.get("press_review") or {}).get("states", {})),
        press_motion_constraints_status=packet["press_motion_constraints"]["status"],
        validation_correction=bool(packet.get("validation_correction")),
    )
    preference = press_history_preference(packet)
    if view.get("presentation_guide"):
        view["review_guidance"] = dict(
            field_query=dict(
                kind="fields",
                fields=["press_motion_constraints", "candidate_motion_columns"],
            ),
            rule="Optional navigation only; use delivered current values/contract/types first. "
            "Full press rules are in input_guide; reused_images is proved same-context pixels, never approval.",
        )
    if preference:
        view["current_review"].update(
            {
                key: preference[key]
                for key in ("evidence_preference", "evidence_preference_source")
            }
        )
    if packet.get("accepted_stage_outcomes"):
        view["current_review"]["completion_evidence_field"] = (
            "input.accepted_stage_outcomes"
        )
    return view


def field(view, name):
    """Return one named public datum, distinguishing absence from applicability."""
    if name not in FIELDS:
        raise ValueError("Unknown public current field")
    packet = view["input"]
    if name == "press_motion_constraints" and name in packet:
        value = packet[name]
        if isinstance(value, dict) and value.get("status") in (
            "present",
            "not_applicable",
            "missing",
        ):
            return deepcopy(value)
    if name in ("candidate_motion_columns", "candidate_motion_units"):
        proposal = packet.get("system0_proposal")
        if not isinstance(proposal, dict):
            return dict(
                status="not_applicable",
                applicable=False,
                reason="This request has no System0 candidate.",
                value=None,
            )
        if name in proposal:
            return dict(
                status="present",
                applicable=True,
                reason="Exact current candidate header.",
                value=deepcopy(proposal[name]),
            )
        # A bound standing header can supply fields omitted from a compact view.
        if name in view.get("standing_context", {}):
            return dict(
                status="present",
                applicable=True,
                reason="Exact bound public standing header.",
                value=deepcopy(view["standing_context"][name]),
            )
        return dict(
            status="missing",
            applicable=True,
            reason="A current candidate exists but this public header is absent.",
            value=None,
        )
    if name in packet:
        return dict(
            status="present",
            applicable=True,
            reason="Exact field in the bound current snapshot.",
            value=deepcopy(packet[name]),
        )
    if name == "validation_context" and packet.get("validation_correction"):
        return dict(
            status="missing",
            applicable=True,
            reason="A native correction exists but its rejected public judgment context is absent.",
            value=None,
        )
    optional = {
        "validation_context": "No native validation-correction record is attached to this request.",
        "press_review": "No press-review record is attached to this request.",
        "eef_control_feedback": "No local EEF feedback record is attached to this request.",
        "mixed_control": "No mixed-control record is attached to this request.",
        "previous_result": "No previous operation result is attached to this request.",
        "new_execution_segments": "No additional earlier execution segments are attached to this request.",
        "pending_transition": "No pending semantic transition is attached to this request.",
        "supervisor_event": "No supervisor event record is attached to this request.",
        "system0_proposal": "This request contains no System0 candidate.",
    }
    if name in optional:
        return dict(
            status="not_applicable", applicable=False, reason=optional[name], value=None
        )
    return dict(
        status="missing",
        applicable=True,
        reason="This current public field is absent; do not invent it or reuse an old snapshot.",
        value=None,
    )
