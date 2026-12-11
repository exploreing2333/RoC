"""Compact comparison of all actor-selected RGB, with exact extrema provenance.

The actor selects a visible target edge and optionally a fixed support edge.
No target geometry, simulator state, success verdict or motion enters this tool.
Full raw-frame queries and every per-frame measurement remain available.
"""

from copy import deepcopy
from pathlib import Path


def collect(selection, selected, *, context, key):
    from event_trigger.launcher import observation_compare, substep_history, history_access
    from .evidence_streams import bound_context

    output, packet = context
    bound = bound_context(output, packet)
    stream = selection.get("stream", "ack")
    options = deepcopy(selection["compare"])
    acks = [r["after_step_id"] for r in selected]
    requested_acks = list(acks)
    if selection.get("stride", 1) != 1:
        raise ValueError(
            "Comparison scans the selected interval without a stride; select steps explicitly"
        )
    request = dict(
        kind="compare_observations",
        steps=acks,
        camera=selection["camera"],
        stream=stream,
        **options,
        images=False,
        **{k: selection[k] for k in ("ticks", "tick_range") if k in selection},
    )
    reference = request["reference"]
    if reference["ack"] not in acks:
        # The explicitly named reference is itself an evidence selection. Read
        # it in this comparison rather than requiring another actor round trip.
        # The normal recorded-history reader still validates episode and time.
        acks = sorted({*acks, reference["ack"]})
        request["steps"] = acks
    if stream == "substeps" and "tick" not in reference:
        index_request = substep_history.normalize(
            dict(
                kind="substeps",
                steps=acks,
                camera=selection["camera"],
                images=False,
                **{k: selection[k] for k in ("ticks", "tick_range") if k in selection},
            ),
            packet["step_id"],
        )
        indices, _, wanted = substep_history.selected_archives(bound, index_request)
        ticks = [
            f["physics_step"]
            for f in indices[reference["ack"]]["frames"]
            if wanted is None or f["physics_step"] in wanted
        ]
        if not ticks:
            raise ValueError("Reference ACK has no selected physics ticks")
        reference["tick"] = ticks[0]
    normalized = observation_compare.normalize(request, packet["step_id"])
    data, _, _ = observation_compare.read(bound, normalized, key)
    data["selected_ack_range"] = [min(requested_acks), max(requested_acks)]
    data["reference_added_to_comparison"] = reference["ack"] not in requested_acks
    data["ack_gaps"] = [
        [a + 1, b - 1] for a, b in zip(requested_acks, requested_acks[1:]) if b > a + 1
    ]
    data["coverage"] = (
        "All selected frames were compared; unavailable measurements and ACK gaps "
        "cannot exclude a transient. EEF-low time is not necessarily target-effect time."
    )
    data["comparison_reference"] = reference
    if not selection.get("images", True):
        return data, []
    summary = data["summary"]
    identities = [(reference["ack"], reference.get("tick"))]
    for role in ("minimum", "maximum", "last"):
        if role in summary:
            entry = summary[role]
            # Detail images have capture-tick metadata but are selected by ACK.
            # Mixing (ACK, None) with (ACK, tick) both duplicated the reference
            # and raised TypeError when extrema included that same ACK.
            identities.append(
                (
                    entry["ack"],
                    entry.get("physics_step") if stream == "substeps" else None,
                )
            )
    identities = sorted(set(identities))
    # Representative extrema are a presentation, not a limit on raw access.
    rgb = dict(
        kind="substeps" if stream == "substeps" else "history",
        steps=sorted({ack for ack, _ in identities}),
        camera=selection["camera"],
        **{
            k: selection[k]
            for k in ("crop", "normalized_crop", "scale")
            if k in selection
        },
    )
    if stream == "substeps":
        rgb["ticks"] = [tick for _, tick in identities]
        api = substep_history
    else:
        rgb["stream"] = stream
        api = history_access
    _, views, _ = api.read(
        bound, api.normalize(rgb, packet["step_id"]), key + "_extrema"
    )
    data["representative_frames"] = [
        dict(ack=ack, physics_step=tick) for ack, tick in identities
    ]
    return data, [Path(v["path"]) for v in views]
