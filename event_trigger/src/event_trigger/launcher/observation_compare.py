"""Actor-selected RGB measurements; no model, simulation, or task-success rule."""

from contextlib import ExitStack
import hashlib
import json
import math
from time import perf_counter
import zipfile

import numpy as np
from PIL import ImageDraw


def resolution(displacement, spread):
    """Report measurement resolution, never object actuation or task success.

    Use the same two-spread convention as the existing RGB history helper.
    The spread is heuristic, not a calibrated probability or physical depth.
    """
    if displacement is None or spread is None:
        return "unavailable"
    if abs(displacement) <= 2 * spread:
        return "within_estimated_spread"
    return "resolved_positive" if displacement > 0 else "resolved_negative"


def normalize(request, maximum):
    from .evidence_api import _closed, _QueryError
    from .history_access import normalize as history
    from .substep_history import normalize as substeps

    _closed(
        request,
        (
            "kind",
            "steps",
            "range",
            "camera",
            "stream",
            "ticks",
            "tick_range",
            "reference",
            "points",
            "anchor_points",
            "samples",
            "images",
        ),
        ("kind", "camera", "reference", "points"),
    )
    stream = request.get("stream", "ack")
    if stream not in ("ack", "detail", "substeps"):
        raise _QueryError(
            "invalid_stream", "Choose one recorded RGB stream: ack, detail or substeps"
        )
    for field in ("points", "anchor_points"):
        if field not in request:
            continue
        values = request[field]
        if (
            not isinstance(values, list)
            or len(values) != 4
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                for v in values
            )
        ):
            raise _QueryError(
                "invalid_region",
                "Select two normalized interior points across a visible color edge",
            )
    for field in ("samples", "images"):
        if type(request.get(field, False)) is not bool:
            raise _QueryError("invalid_request", field + " must be boolean")
    reference = request["reference"]
    keys = ("ack", "tick") if stream == "substeps" else ("ack",)
    _closed(reference, keys, keys)
    if any(type(reference[k]) is not int or reference[k] < 1 for k in keys):
        raise _QueryError(
            "invalid_reference", "Reference must name a recorded actual ACK/tick"
        )
    selection = {
        k: v
        for k, v in request.items()
        if k in ("steps", "range", "camera", "ticks", "tick_range")
    }
    if stream != "substeps" and any(k in selection for k in ("ticks", "tick_range")):
        raise _QueryError(
            "invalid_reference", "Physics ticks require the substeps stream"
        )
    base = (substeps if stream == "substeps" else history)(
        dict(kind="history", images=False, **selection), maximum
    )
    if reference["ack"] not in base["queries"][0]["steps"]:
        raise _QueryError(
            "invalid_reference",
            "Include the reference ACK in your selected observations",
        )
    return dict(
        base,
        kind="compare_observations",
        stream=stream,
        reference=reference,
        points=request["points"],
        samples=request.get("samples", False),
        images=request.get("images", False),
        **{k: request[k] for k in ("anchor_points",) if k in request},
    )


def sources(bound, request):
    from .evidence_api import _inside, _load, _QueryError
    from .observation_sources import detail_source
    from event_trigger.history_io import read_transitions

    camera = request["queries"][0]["camera"]
    stream = request["stream"]
    if stream == "substeps":
        from .substep_history import selected_archives

        indices, archives, wanted = selected_archives(bound, request)
        for ack, index in indices.items():
            for frame in index["frames"]:
                tick = frame["physics_step"]
                if wanted is not None and tick not in wanted:
                    continue
                images = [im for im in frame["cameras"] if im["camera"] == camera]
                if len(images) != 1 or images[0]["entry"] != f"{tick:09d}/{camera}.png":
                    raise _QueryError(
                        "image_unavailable", "Recorded camera/tick identity differs"
                    )
                yield dict(
                    images[0],
                    ack=ack,
                    physics_step=tick,
                    stream=stream,
                    archive=str(archives[ack]),
                    capture_phase=index.get("capture_phase", "unknown"),
                    rendering=index.get("rendering", "unknown"),
                )
        return
    root = bound["root"]
    manifest = _inside(root, root / "episode/rollout/experience/manifest.json")
    episode = _load(bound["event"]["input_path"]).get("episode_id")
    if _load(manifest).get("episode_id") not in (None, episode):
        raise _QueryError("cross_episode_history", "History belongs to another episode")
    rows = {r["after_step_id"]: r for r in read_transitions(manifest)}
    for ack in request["queries"][0]["steps"]:
        if ack not in rows:
            raise _QueryError(
                "ack_not_recorded", "Comparison requires completed actual ACKs"
            )
        if stream == "detail":
            yield detail_source(bound, ack, camera)
        else:
            images = [im for im in rows[ack]["after_images"] if im["camera"] == camera]
            if len(images) != 1:
                raise _QueryError("image_unavailable", "Native camera is not unique")
            yield dict(
                camera=camera,
                path=str(_inside(root, images[0]["path"])),
                ack=ack,
                stream=stream,
                capture_phase="actual_ack_observation",
                rendering="native_ack_rgb",
            )


def read(bound, request, request_id):
    from .evidence_api import _inside, _load, _encoded, _QueryError
    from .observation_sources import decode
    from event_trigger.engine.rgb_edge import Boundary

    start = perf_counter()
    selected = list(sources(bound, request))

    def is_reference(source):
        return source["ack"] == request["reference"]["ack"] and (
            request["stream"] != "substeps"
            or source["physics_step"] == request["reference"]["tick"]
        )

    references = [source for source in selected if is_reference(source)]
    if len(references) != 1:
        raise _QueryError(
            "invalid_reference",
            "Reference must be in the exact selected recorded frames",
        )
    directory = _inside(
        bound["root"],
        bound["root"]
        / "delegation/workers"
        / bound["worker"]
        / "evidence"
        / f"context_{bound['generation']}_{bound['epoch']}",
    )
    destination = directory / request_id
    destination.mkdir(parents=True, exist_ok=True)
    samples = []
    images = []
    with ExitStack() as stack:
        archives = {
            path: stack.enter_context(zipfile.ZipFile(path))
            for path in {s["archive"] for s in selected if "archive" in s}
        }

        def load(source):
            raw = (
                archives[source["archive"]].read(source["entry"])
                if "archive" in source
                else None
            )
            return decode(source, raw)

        ref, reference = load(references[0])
        target = anchor = None
        errors = {}
        try:
            target = Boundary(np.asarray(ref, dtype=float) / 255.0, request["points"])
        except ValueError as error:
            errors["target"] = str(error)
        anchor_requested = "anchor_points" in request
        if anchor_requested:
            try:
                directions = []
                for points in (request["points"], request["anchor_points"]):
                    v = (np.array(points[2:]) - points[:2]) * [
                        ref.width - 1,
                        ref.height - 1,
                    ]
                    directions.append(v / np.linalg.norm(v))
                if float(directions[0] @ directions[1]) < 0.995:
                    raise ValueError(
                        "Relative edge scans require parallel directions with the same sign"
                    )
                anchor = Boundary(
                    np.asarray(ref, dtype=float) / 255.0, request["anchor_points"]
                )
            except ValueError as error:
                errors["anchor"] = str(error)
        unavailable = (
            "; ".join(name + ": " + message for name, message in errors.items()) or None
        )
        compatibility = tuple(
            reference.get(k)
            for k in ("stream", "rendering", "capture_phase", "width", "height")
        )
        for source in selected:
            im, identity = load(source)
            compatible = (
                tuple(
                    identity.get(k)
                    for k in ("stream", "rendering", "capture_phase", "width", "height")
                )
                == compatibility
            )
            rgb = np.asarray(im, dtype=float) / 255.0
            target_value = (
                target.measure(rgb) if target is not None and compatible else None
            )
            baseline = (
                anchor.measure(rgb) if anchor is not None and compatible else None
            )
            value = target_value
            if anchor_requested:
                value = (
                    [
                        round(target_value[0] - baseline[0], 3),
                        round(target_value[1] + baseline[1], 3),
                    ]
                    if target_value is not None and baseline is not None
                    else None
                )
            samples.append(
                dict(
                    source=identity,
                    displacement_px=value[0] if value else None,
                    spread_px=value[1] if value else None,
                    motion_resolution=resolution(*(value if value else (None, None))),
                    target_image_displacement_px=target_value[0]
                    if target_value
                    else None,
                    anchor_image_displacement_px=baseline[0] if baseline else None,
                    status="measured" if value else "unavailable",
                    **(dict(reason="incompatible_capture") if not compatible else {}),
                )
            )
        if request["images"]:
            from .history_access import MAX_PIXELS

            if ref.width * ref.height > MAX_PIXELS:
                raise _QueryError(
                    "response_too_large",
                    "Reference image exceeds physical output capacity",
                    estimated_pixels=ref.width * ref.height,
                )
            draw = ImageDraw.Draw(ref)
            for key, color in (("points", "yellow"), ("anchor_points", "cyan")):
                if key in request:
                    p = request[key]
                    draw.line(
                        [
                            (p[0] * (ref.width - 1), p[1] * (ref.height - 1)),
                            (p[2] * (ref.width - 1), p[3] * (ref.height - 1)),
                        ],
                        fill=color,
                        width=2,
                    )
            path = destination / "reference.png"
            ref.save(path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            cache_path = directory / "context/image_receipts.json"
            cache = _load(cache_path) if cache_path.exists() else {}
            valid = (
                cache.get("episode_id")
                == _load(bound["event"]["input_path"]).get("episode_id")
                and cache.get("generation") == f"{bound['generation']}:{bound['epoch']}"
            )
            if not valid or sha not in cache.get("representations", []):
                images.append(
                    dict(
                        path=str(path),
                        sha256=sha,
                        camera=reference["camera"],
                        role="requested_history_rgb",
                    )
                )
    measured = [
        (i, row) for i, row in enumerate(samples) if row["displacement_px"] is not None
    ]

    def brief(item):
        i, row = item
        return dict(
            sample=i,
            ack=row["source"]["ack"],
            physics_step=row["source"].get("physics_step"),
            displacement_px=row["displacement_px"],
            spread_px=row["spread_px"],
            motion_resolution=row["motion_resolution"],
        )

    summary = dict(
        selected=len(samples),
        measured=len(measured),
        unavailable=len(samples) - len(measured),
    )
    if measured:
        summary.update(
            first=brief(measured[0]),
            last=brief(measured[-1]),
            minimum=brief(min(measured, key=lambda x: x[1]["displacement_px"])),
            maximum=brief(max(measured, key=lambda x: x[1]["displacement_px"])),
        )
    record_id = (
        "comparison_"
        + hashlib.sha256(
            _encoded(
                dict(
                    episode=_load(bound["event"]["input_path"]).get("episode_id"),
                    request=request,
                )
            ).encode()
        ).hexdigest()[:24]
    )
    record_path = _inside(
        bound["root"], bound["root"] / "delegation/memory" / (record_id + ".json")
    )
    record_path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(
        method="parallel_color_boundary",
        stream=request["stream"],
        reference=reference,
        points=request["points"],
        anchor_points=request.get("anchor_points"),
        summary=summary,
        measurement_status=(
            "relative_measured"
            if request.get("anchor_points")
            else "target_image_measured"
        )
        if measured
        else "unavailable",
        reference_status=dict(
            target=dict(
                status="ready" if target is not None else "unavailable",
                feature_mode=target.feature_mode if target is not None else None,
                error=errors.get("target"),
            ),
            anchor=dict(
                status=("ready" if anchor is not None else "unavailable")
                if anchor_requested
                else "not_requested",
                feature_mode=anchor.feature_mode if anchor is not None else None,
                error=errors.get("anchor"),
            ),
        ),
        component_measurements=dict(
            target=sum(s["target_image_displacement_px"] is not None for s in samples),
            anchor=sum(s["anchor_image_displacement_px"] is not None for s in samples),
            combined=len(measured),
        ),
        interpretation=(
            "Some selected RGB observations produced image-displacement measurements; "
            "read each sample status, motion_resolution and anchor status before interpreting them. "
            "Within_estimated_spread does not distinguish displacement from measurement variation; "
            "it proves neither target movement nor absence of movement."
            if measured
            else "No combined displacement measurement was produced. This is unknown, not zero motion "
            "or evidence of failed actuation. Component measurements remain in the full record."
        ),
        reference_error=unavailable,
        record_id=record_id,
        full_record_path=str(record_path),
        limitations="Pixel displacement only, not task success. Spread is heuristic, not a confidence probability. "
        "Motion resolution uses twice that spread, not a physical actuation threshold. "
        "Unavailable is not zero motion. Without an anchor, camera motion is not removed; "
        "a parallel anchor only subtracts its local projected motion, not parallax or arbitrary camera rotation.",
        compute_seconds=round(perf_counter() - start, 4),
    )
    record = dict(
        record_type="observation_comparison",
        at_ack=max(s["ack"] for s in selected),
        **data,
        samples=samples,
    )
    pending = record_path.with_suffix(".pending")
    pending.write_text(_encoded(record))
    pending.replace(record_path)
    if request["samples"]:
        # Keep every measurement; do not repeat long paths/hashes per model row.
        # Row i resolves to full_record_path.samples[i] for complete provenance.
        data["sample_columns"] = [
            "ack",
            "physics_step",
            "displacement_px",
            "spread_px",
            "status",
        ]
        data["samples"] = [
            [
                row["source"]["ack"],
                row["source"].get("physics_step"),
                row["displacement_px"],
                row["spread_px"],
                row["status"],
            ]
            for row in samples
        ]
        data["sample_provenance"] = (
            "Row i resolves to samples[i] in the full record; all identities and unavailable reasons are retained there."
        )
    return data, images, directory
