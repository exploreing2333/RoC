"""Actor-selected RGB from recorded, already executed physics steps."""

import hashlib
import io
import json
import math
from pathlib import Path
import zipfile
from contextlib import ExitStack


def _archive(path, entry):
    from .evidence_api import _QueryError

    try:
        with zipfile.ZipFile(path) as z:
            return z.read(entry)
    except (OSError, zipfile.BadZipFile, RuntimeError, EOFError, KeyError) as error:
        raise _QueryError(
            "substep_archive_unavailable",
            "Recorded substep RGB could not be read; current review is preserved",
            error_type=type(error).__name__,
        ) from error


def normalize(request, maximum):
    from .evidence_api import _closed, _QueryError
    from .history_access import normalize as history

    _closed(
        request,
        (
            "kind",
            "steps",
            "range",
            "camera",
            "cameras",
            "ticks",
            "tick_range",
            "crop",
            "normalized_crop",
            "scale",
            "images",
        ),
        ("kind",),
    )
    if "camera" not in request and "cameras" not in request:
        raise _QueryError(
            "invalid_camera_or_arm", "Choose the native camera(s) yourself"
        )
    if "ticks" in request and "tick_range" in request:
        raise _QueryError(
            "invalid_physics_selection", "Choose ticks or an inclusive tick_range"
        )
    if "ticks" in request and (
        not isinstance(request["ticks"], list)
        or not request["ticks"]
        or any(type(x) is not int or x < 1 for x in request["ticks"])
        or len(set(request["ticks"])) != len(request["ticks"])
    ):
        raise _QueryError(
            "invalid_physics_selection",
            "Ticks must be distinct recorded positive integers",
        )
    if "tick_range" in request:
        v = request["tick_range"]
        if (
            not isinstance(v, list)
            or len(v) != 2
            or any(type(x) is not int for x in v)
            or not 1 <= v[0] <= v[1]
        ):
            raise _QueryError(
                "invalid_physics_selection", "tick_range is inclusive [first,last]"
            )
    base = history(
        {k: v for k, v in request.items() if k not in ("ticks", "tick_range")}, maximum
    )
    return dict(
        base,
        kind="substeps",
        **{k: request[k] for k in ("ticks", "tick_range") if k in request},
    )


def coverage(root):
    """Navigation only; no automatic image selection or task outcome."""
    from .evidence_api import _inside

    root = Path(root)
    path = _inside(root, root / "episode/rollout/substep_rgb/status.json")
    if not path.exists():
        return dict(recorded=False, reason="Optional substep RGB was not configured")
    d = json.loads(path.read_text())
    return dict(
        recorded=True,
        recording=d.get("recording"),
        last_published_ack=d.get("last_published_ack"),
        recording_error_type=(d.get("error") or {}).get("type"),
        query_kind="substeps",
        index="Use images:false with your chosen ACKs/camera(s) for recorded tick bounds",
    )


def selected_archives(bound, request):
    from .evidence_api import _inside, _load, _sha, _QueryError
    from event_trigger.history_io import read_transitions

    root = bound["root"]
    packet = _load(bound["event"]["input_path"])
    manifest = _inside(root, root / "episode/rollout/experience/manifest.json")
    if _load(manifest).get("episode_id") not in (None, packet.get("episode_id")):
        raise _QueryError(
            "cross_episode_history", "History belongs to a different episode"
        )
    actual = {
        r["after_step_id"]: r
        for r in read_transitions(manifest)
        if r["after_step_id"] <= bound["event"]["step_id"]
    }
    acks = sorted({s for q in request["queries"] for s in q["steps"]})
    indices = {}
    archives = {}
    for ack in acks:
        if ack not in actual:
            raise _QueryError(
                "ack_not_recorded", "Requested ACK has no completed native receipt"
            )
        path = _inside(root, root / f"episode/rollout/substep_rgb/ack_{ack:06d}.zip")
        if not path.is_file():
            raise _QueryError(
                "substeps_not_recorded",
                "No substep RGB was recorded for this ACK; equal endpoints cannot exclude an intervening event",
                ack=ack,
            )
        index = json.loads(_archive(path, "index.json"))
        if (
            index.get("protocol") != "actual_substep_rgb_v1"
            or index.get("episode_id") != packet.get("episode_id")
            or index.get("ack") != ack
            or index.get("complete") is not True
            or not index.get("frames")
        ):
            raise _QueryError(
                "invalid_substep_archive",
                "Archive lacks this episode and completed ACK binding",
            )
        frames = index["frames"]
        ticks = [f["physics_step"] for f in frames]
        if any(type(t) is not int for t in ticks) or ticks != list(
            range(ticks[0], ticks[-1] + 1)
        ):
            raise _QueryError(
                "invalid_substep_archive", "Recorded physics RGB has a continuity gap"
            )
        count = actual[ack].get("physics_substeps")
        if count is not None and count != len(frames):
            raise _QueryError(
                "invalid_substep_archive",
                "RGB count differs from actual native physics count",
            )
        indices[ack] = index
        archives[ack] = path
    wanted = None
    if "ticks" in request:
        wanted = set(request["ticks"])
    available = {f["physics_step"] for d in indices.values() for f in d["frames"]}
    if "tick_range" in request:
        first, last = request["tick_range"]
        if first < min(available) or last > max(available):
            raise _QueryError(
                "physics_tick_not_recorded",
                "Only recorded ticks inside the selected actual ACKs may be read",
            )
        wanted = set(range(first, last + 1))
    if wanted is not None and not wanted <= available:
        raise _QueryError(
            "physics_tick_not_recorded",
            "Only selected ACKs and their recorded actual ticks may be read",
        )
    return indices, archives, wanted


def read(bound, request, request_id):
    with ExitStack() as stack:
        return _read(bound, request, request_id, stack)


def _read(bound, request, request_id, stack):
    from PIL import Image, ImageDraw
    from .evidence_api import _inside, _load, _sha, _QueryError
    from .history_access import MAX_PIXELS, crop_box

    root = bound["root"]
    packet = _load(bound["event"]["input_path"])
    indices, archives, wanted = selected_archives(bound, request)
    plans = []
    pixels = 0
    for q in request["queries"]:
        frames = []
        dimensions = None
        for ack in q["steps"]:
            for f in indices[ack]["frames"]:
                tick = f["physics_step"]
                if wanted is not None and tick not in wanted:
                    continue
                images = [x for x in f["cameras"] if x.get("camera") == q["camera"]]
                if len(images) != 1:
                    raise _QueryError("image_unavailable", "Substep camera is missing")
                image = images[0]
                w, h = image["width"], image["height"]
                crop = crop_box(q, w, h)
                if crop:
                    x0, y0, x1, y1 = crop
                    if x1 > w or y1 > h:
                        raise _QueryError(
                            "invalid_crop", "Crop exceeds actual substep RGB bounds"
                        )
                    w, h = x1 - x0, y1 - y0
                scale = q.get("scale", 1)
                shape = (w * scale, h * scale + 20)
                if dimensions is not None and shape != dimensions:
                    raise _QueryError(
                        "image_unavailable", "Selected actual RGB dimensions differ"
                    )
                dimensions = shape
                frames.append((ack, tick, image))
        if not frames:
            raise _QueryError(
                "physics_tick_not_recorded", "No selected actual RGB frames"
            )
        w, h = dimensions
        columns = max(1, min(len(frames), 1536 // w))
        pixels += columns * w * math.ceil(len(frames) / columns) * h
        plans.append((q, frames))
    if request.get("images", True) and pixels > MAX_PIXELS:
        raise _QueryError(
            "response_too_large",
            "Selected RGB exceeds tool capacity; choose cameras, ticks or crop yourself. No frames were sampled or discarded.",
            estimated_pixels=pixels,
            capacity_pixels=MAX_PIXELS,
        )
    directory = _inside(
        root,
        root
        / "delegation/workers"
        / bound["worker"]
        / "evidence"
        / f"context_{bound['generation']}_{bound['epoch']}",
    )
    cache_path = directory / "context/image_receipts.json"
    cache = _load(cache_path) if cache_path.is_file() else {}
    valid = (
        cache.get("episode_id") == packet.get("episode_id")
        and cache.get("generation") == f"{bound['generation']}:{bound['epoch']}"
    )
    proved = set(cache.get("representations", [])) if valid else set()
    destination = directory / request_id
    destination.mkdir(parents=True, exist_ok=True)
    selections = []
    views = []
    opened = {}
    for n, (q, frames) in enumerate(plans):
        metadata = [
            dict(
                ack=a,
                physics_ticks=[
                    indices[a]["frames"][0]["physics_step"],
                    indices[a]["frames"][-1]["physics_step"],
                ],
                recorded_frames=len(indices[a]["frames"]),
                timestep_s=indices[a]["timestep_s"],
                stream="substeps",
                capture_phase=indices[a].get("capture_phase", "unknown"),
                rendering=indices[a].get("rendering", "native RGB"),
                cameras=[
                    {k: im[k] for k in ("camera", "width", "height")}
                    for im in indices[a]["frames"][0]["cameras"]
                ],
            )
            for a in q["steps"]
        ]
        result = dict(
            selection=q,
            index=metadata,
            actual_frames=[],
            image_path=None,
            status="index_only",
        )
        if request.get("images", True):
            rendered = []
            for ack, tick, imeta in frames:
                entry = f"{tick:09d}/{q['camera']}.png"
                if imeta["entry"] != entry:
                    raise _QueryError(
                        "invalid_substep_archive", "RGB entry identity changed"
                    )
                if ack not in opened:
                    opened[ack] = stack.enter_context(zipfile.ZipFile(archives[ack]))
                raw = opened[ack].read(entry)
                if hashlib.sha256(raw).hexdigest() != imeta["sha256"]:
                    raise _QueryError(
                        "invalid_substep_archive", "Actual RGB hash changed"
                    )
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                if im.size != (imeta["width"], imeta["height"]):
                    raise _QueryError(
                        "invalid_substep_archive", "RGB dimensions changed"
                    )
                crop = crop_box(q, im.width, im.height)
                if crop:
                    im = im.crop(crop)
                scale = q.get("scale", 1)
                if scale != 1:
                    im = im.resize(
                        (im.width * scale, im.height * scale), Image.Resampling.NEAREST
                    )
                rendered.append(im)
                result["actual_frames"].append(dict(ack=ack, physics_step=tick))
            w, h = rendered[0].size
            if any(im.size != (w, h) for im in rendered):
                raise _QueryError("image_unavailable", "Selected RGB dimensions differ")
            columns = max(1, min(len(rendered), 1536 // w))
            canvas = Image.new(
                "RGB",
                (columns * w, math.ceil(len(rendered) / columns) * (h + 20)),
                "white",
            )
            draw = ImageDraw.Draw(canvas)
            for i, (im, (ack, tick, _)) in enumerate(zip(rendered, frames)):
                x, y = (i % columns) * w, (i // columns) * (h + 20)
                draw.text((x + 3, y + 3), f"ACK{ack} phys{tick}", fill="black")
                canvas.paste(im, (x, y + 20))
            path = destination / f"substeps_{n}.png"
            canvas.save(path)
            sha = _sha(path)
            if sha in proved:
                result.update(
                    status="reuse",
                    image_sha256=sha,
                    meaning="Exact RGB representation already delivered in this worker context",
                )
            else:
                result.update(image_path=str(path), status="ok")
                views.append(
                    dict(
                        path=str(path),
                        camera=q["camera"],
                        role="requested_history_rgb",
                        sha256=sha,
                    )
                )
        selections.append(result)
    return (
        dict(
            selections=selections,
            through_ack=bound["event"]["step_id"],
            meaning="Actual intermediate RGB only. No object state, score or predicted outcome.",
        ),
        views,
        directory,
    )
