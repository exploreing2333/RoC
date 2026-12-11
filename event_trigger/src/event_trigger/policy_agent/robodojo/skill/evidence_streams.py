"""Expose existing actual RGB streams through the single-actor evidence tool.

Reuse the same episode/ACK/hash checks as the generic evidence interface. No
simulator access, outcome inference, image delivery claim or extra model turn.
"""

import hashlib
import json
import math
from pathlib import Path


def bound_context(output, packet):
    output = Path(output).resolve()
    source = Path(packet["full_observation_path"]).resolve()
    if not source.is_relative_to(output / "observations"):
        raise ValueError("Evidence packet must belong to the current rollout")
    stored = json.loads(source.read_text())
    if (stored.get("episode_id"), stored.get("step_id"), stored.get("request_id")) != (
        packet.get("episode_id"),
        packet.get("step_id"),
        packet.get("request_id"),
    ):
        raise ValueError("Evidence packet identity changed")
    return dict(
        root=output.parent.parent,
        worker="single-evidence",
        generation=0,
        epoch=0,
        event=dict(input_path=str(source), step_id=packet["step_id"]),
    )


def collect(selection, selected, *, context, key):
    from event_trigger.launcher import history_access, substep_history
    from PIL import Image

    output, packet = context
    bound = bound_context(output, packet)
    stream = selection.get("stream", "ack")
    request = dict(
        kind="substeps" if stream == "substeps" else "history",
        steps=[row["after_step_id"] for row in selected],
        camera=selection["camera"],
        **{
            k: selection[k]
            for k in (
                "crop",
                "normalized_crop",
                "scale",
                "ticks",
                "tick_range",
                "images",
            )
            if k in selection
        },
    )
    if stream != "substeps":
        if "ticks" in request or "tick_range" in request:
            raise ValueError("ticks and tick_range require stream=substeps")
        request.update(stream=stream, fields=selection.get("fields", []))
    api = substep_history if stream == "substeps" else history_access
    # Preserve structured error codes and capacity/selection details so the
    # actor can adjust this read instead of interpreting a blank result.
    normalized = api.normalize(request, packet["step_id"])
    value, views, _ = api.read(bound, normalized, key)
    paths = [Path(view["path"]) for view in views]
    # Reuse the actor's explicit fixed-camera region on later reviews. Bind the
    # selection to known ordinary ACK images; it never marks their pixels seen.
    if (
        stream != "substeps"
        and paths
        and ("crop" in selection or "normalized_crop" in selection)
    ):
        sources = [
            next(
                im for im in row["after_images"] if im["camera"] == selection["camera"]
            )
            for row in selected
        ]
        with Image.open(sources[0]["path"]) as frame:
            width, height = frame.size
        native_w, native_h = width, height
        if stream == "detail":
            from event_trigger.launcher.observation_sources import detail_source

            detail = detail_source(
                bound, selected[0]["after_step_id"], selection["camera"]
            )
            native_w, native_h = detail["width"], detail["height"]
        crop = selection.get("normalized_crop")
        if crop is None:
            x0, y0, x1, y1 = selection["crop"]
            crop = [x0 / native_w, y0 / native_h, x1 / native_w, y1 / native_h]
        raw_crop = [
            math.floor(crop[0] * width),
            math.floor(crop[1] * height),
            math.ceil(crop[2] * width),
            math.ceil(crop[3] * height),
        ]
        scale = min(4, max(1, round(selection.get("scale", 1) * native_w / width)))
        for path in paths:
            path.with_suffix(path.suffix + ".sources.json").write_text(
                json.dumps(
                    dict(
                        image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        source_images=sources,
                        crop=raw_crop,
                        scale=scale,
                        camera=selection["camera"],
                        stream=stream,
                        selection_only=True,
                    )
                )
            )
    return value, paths
