"""Agent-selected actual history, without a frame-count or grouping policy."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


FIELDS = (
    "before_step_id",
    "after_step_id",
    "source",
    "executed_action",
    "before_eef",
    "after_eef",
    "before_state",
    "after_state",
    "target",
    "controller_status",
    "eef_control_feedback",
    "measured_eef_motion",
    "physics_substeps",
    "simulation_duration_s",
    "before_images",
    "after_images",
)
DEFAULT_FIELDS = (
    "before_step_id",
    "after_step_id",
    "source",
    "executed_action",
    "before_eef",
    "after_eef",
)
# Physical tool capacities, not a choice of which evidence the agent should see.
MAX_PIXELS = 8_000_000


def crop_box(query, width, height):
    if "normalized_crop" not in query:
        return query.get("crop")
    x0, y0, x1, y1 = query["normalized_crop"]
    return [
        math.floor(x0 * width),
        math.floor(y0 * height),
        math.ceil(x1 * width),
        math.ceil(y1 * height),
    ]


def normalize(request, maximum):
    from .evidence_api import _closed, _selection, _QueryError, CAMERAS

    allowed = (
        "kind",
        "steps",
        "range",
        "camera",
        "cameras",
        "arm",
        "crop",
        "normalized_crop",
        "scale",
        "fields",
        "images",
        "stream",
    )
    _closed(request, allowed, ("kind",))
    if ("steps" in request) == ("range" in request):
        raise _QueryError(
            "invalid_ack",
            "Choose exact steps or one inclusive range; no sampling is performed",
        )
    steps = request.get("steps")
    if "range" in request:
        interval = request["range"]
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or any(type(x) is not int for x in interval)
            or not 1 <= interval[0] <= interval[1] <= maximum
        ):
            raise _QueryError(
                "invalid_ack", "Range must contain already executed ACKs, inclusive"
            )
        steps = list(range(interval[0], interval[1] + 1))
    if "camera" in request and "cameras" in request:
        raise _QueryError("invalid_camera_or_arm", "Choose camera or cameras, not both")
    cameras = request.get(
        "cameras", [request["camera"]] if "camera" in request else list(CAMERAS)
    )
    if (
        not isinstance(cameras, list)
        or not cameras
        or any(x not in CAMERAS for x in cameras)
        or len(set(cameras)) != len(cameras)
    ):
        raise _QueryError("invalid_camera_or_arm", "Choose any distinct native cameras")
    if type(request.get("images", True)) is not bool:
        raise _QueryError("invalid_request", "images must be boolean")
    if request.get("stream", "ack") not in ("ack", "detail"):
        raise _QueryError("invalid_stream", "History stream is ack or detail")
    fields = request.get("fields", list(DEFAULT_FIELDS))
    if (
        not isinstance(fields, list)
        or len(set(fields)) != len(fields)
        or any(x not in FIELDS for x in fields)
    ):
        raise _QueryError(
            "invalid_fields",
            "Choose actual public robot-record fields",
            allowed_fields=list(FIELDS),
        )
    queries = [
        _selection(
            dict(
                steps=steps,
                camera=camera,
                **{
                    k: request[k]
                    for k in ("arm", "crop", "normalized_crop", "scale")
                    if k in request
                },
            ),
            maximum,
        )
        for camera in cameras
    ]
    return dict(
        kind="history",
        flexible=True,
        queries=queries,
        fields=fields,
        images=request.get("images", True),
        stream=request.get("stream", "ack"),
    )


def read(bound, request, request_id):
    from PIL import Image, ImageDraw
    from .evidence_api import (
        _inside,
        _load,
        _encoded,
        _sha,
        _QueryError,
        MAX_DATA_BYTES,
    )
    from event_trigger.history_io import read_transitions

    root = bound["root"]
    manifest = _inside(root, root / "episode/rollout/experience/manifest.json")
    history = _load(manifest)
    packet = _load(bound["event"]["input_path"])
    if history.get("episode_id") and packet.get("episode_id") != history["episode_id"]:
        raise _QueryError(
            "cross_episode_history", "History belongs to a different episode"
        )
    all_rows = {
        row["after_step_id"]: row
        for row in read_transitions(manifest)
        if row["after_step_id"] <= bound["event"]["step_id"]
    }
    wanted = sorted({ack for query in request["queries"] for ack in query["steps"]})
    if any(ack not in all_rows for ack in wanted):
        raise _QueryError(
            "ack_not_recorded",
            "Requested ACK is absent; no partial history is returned",
        )
    arms = {query.get("arm") for query in request["queries"]}
    arm = next(iter(arms)) if len(arms) == 1 else None
    cameras = {query["camera"] for query in request["queries"]}
    records = []
    for ack in wanted:
        row = all_rows[ack]
        value = {
            name: deepcopy(row[name])
            for name in request.get("fields", DEFAULT_FIELDS)
            if name in row
        }
        value["after_step_id"] = ack
        for name in ("before_images", "after_images"):
            if name in value:
                images = [im for im in value[name] if im["camera"] in cameras]
                for image in images:
                    _inside(root, image["path"])
                value[name] = images
        if arm:
            for name in ("before_eef", "after_eef", "target", "measured_eef_motion"):
                if isinstance(value.get(name), dict):
                    value[name] = {arm: value[name][arm]} if arm in value[name] else {}
            for name in ("before_state", "after_state", "executed_action"):
                if name in value:
                    offset = 0 if arm == "left" else 7
                    value[name] = value[name][offset : offset + 7]
        records.append(value)
    size = len(_encoded(records).encode())
    if size > MAX_DATA_BYTES:
        raise _QueryError(
            "response_too_large",
            "Selected records exceed tool capacity; choose the evidence or fields you need. No records were truncated.",
            estimated_text_bytes=size,
            capacity_text_bytes=MAX_DATA_BYTES,
        )
    directory = _inside(
        root,
        root
        / "delegation/workers"
        / bound["worker"]
        / "evidence"
        / ("context_" + str(bound["generation"]) + "_" + str(bound["epoch"])),
    )
    destination = directory / request_id
    destination.mkdir(parents=True, exist_ok=True)
    cache_path = directory / "context/image_receipts.json"
    cache = _load(cache_path) if cache_path.exists() else {}
    valid = cache.get("episode_id") == packet.get("episode_id") and cache.get(
        "generation"
    ) == str(bound["generation"]) + ":" + str(bound["epoch"])
    seen = set(map(tuple, cache.get("images", []))) if valid else set()
    representations = set(cache.get("representations", [])) if valid else set()
    plans = []
    planned = {}
    stream = request.get("stream", "ack")
    pixels = 0
    for query in request["queries"]:
        signature = _encoded(query)
        if signature in planned:
            plans.append((query, None, planned[signature]))
            continue
        planned[signature] = len(plans)
        frames = []
        reused = []
        shape = None
        for ack in query["steps"] if request.get("images", True) else []:
            row = all_rows[ack]
            sources = [
                item
                for item in row.get("after_images", [])
                if item["camera"] == query["camera"]
            ]
            if len(sources) != 1:
                raise _QueryError(
                    "image_unavailable", "Requested camera has no unique actual image"
                )
            source = sources[0]
            if stream == "detail":
                from .observation_sources import detail_source, decode

                source = detail_source(bound, ack, query["camera"])
                decode(source)  # Validate the recorded bytes before reuse.
            path = _inside(root, source["path"])
            with Image.open(path) as im:
                width, height = im.size
            crop = crop_box(query, width, height)
            if crop:
                x0, y0, x1, y1 = crop
                if x1 > width or y1 > height:
                    raise _QueryError(
                        "invalid_crop",
                        "Crop must lie inside every requested actual image",
                    )
            scale = query.get("scale", 1)
            unchanged = (not crop or crop == [0, 0, width, height]) and scale == 1
            if unchanged and (
                (stream == "ack" and ack == bound["event"]["step_id"])
                or (query["camera"], _sha(path)) in seen
            ):
                reused.append(ack)
                continue
            if crop:
                width, height = x1 - x0, y1 - y0
            current_shape = (width * scale, height * scale + 20)
            if shape is not None and shape != current_shape:
                raise _QueryError(
                    "image_unavailable", "Camera size changed across selected frames"
                )
            shape = current_shape
            frames.append((ack, source))
        if frames:
            w, h = shape
            columns = max(1, min(len(frames), 1536 // w))
            pixels += columns * w * math.ceil(len(frames) / columns) * h
        plans.append((query, frames, reused))
    if pixels > MAX_PIXELS:
        raise _QueryError(
            "response_too_large",
            "Selected RGB exceeds tool capacity; choose cameras, frames or crop yourself. No frames were selected or discarded by the host.",
            estimated_pixels=pixels,
            capacity_pixels=MAX_PIXELS,
        )
    selections = []
    views = []
    seen_views = set()
    for index, (query, frames, reused) in enumerate(plans):
        if frames is None:
            selections.append(
                dict(
                    selection=query,
                    status="reuse",
                    reader=dict(reuse_batch_result=reused),
                )
            )
            continue
        result = dict(
            image_path=None,
            actual_frames=[],
            reuse_delivered_acks=reused,
            camera=query["camera"],
            stream=stream,
            crop=query.get("crop"),
            scale=query.get("scale", 1),
        )
        if "normalized_crop" in query:
            result["normalized_crop"] = query["normalized_crop"]
        if frames:
            rendered = []
            for ack, source in frames:
                with Image.open(source["path"]) as im:
                    im = im.convert("RGB")
                crop = crop_box(query, im.width, im.height)
                if crop:
                    im = im.crop(crop)
                scale = query.get("scale", 1)
                if scale != 1:
                    im = im.resize(
                        (im.width * scale, im.height * scale), Image.Resampling.NEAREST
                    )
                rendered.append(im)
            width, height = rendered[0].size
            if any(im.size != (width, height) for im in rendered):
                raise _QueryError(
                    "image_unavailable", "Camera size changed across selected frames"
                )
            columns = max(1, min(len(frames), 1536 // width))
            image = Image.new(
                "RGB",
                (columns * width, math.ceil(len(frames) / columns) * (height + 20)),
                "white",
            )
            draw = ImageDraw.Draw(image)
            for i, (im, (ack, source)) in enumerate(zip(rendered, frames)):
                x, y = (i % columns) * width, (i // columns) * (height + 20)
                draw.text(
                    (x + 4, y + 3),
                    f"{stream} {query['camera']} ACK {ack}",
                    fill="black",
                )
                image.paste(im, (x, y + 20))
            path = destination / f"camera_{index}.png"
            image.save(path)
            image_hash = _sha(path)
            result["actual_frames"] = [
                dict(
                    ack=ack,
                    **(
                        {
                            k: source[k]
                            for k in (
                                "width",
                                "height",
                                "physics_step",
                                "capture_phase",
                                "rendering",
                            )
                            if k in source
                        }
                        if stream == "detail"
                        else {}
                    ),
                )
                for ack, source in frames
            ]
            if image_hash in representations:
                result["reuse_delivered_acks"] = sorted(
                    set(reused + [ack for ack, _ in frames])
                )
            else:
                result["image_path"] = str(path)
                if not query.get("crop") and not query.get("normalized_crop"):
                    path.with_suffix(".png.sources.json").write_text(
                        json.dumps(
                            dict(
                                image_sha256=image_hash,
                                source_images=[source for _, source in frames],
                            )
                        )
                    )
                if image_hash not in seen_views:
                    views.append(
                        dict(
                            path=str(path),
                            camera=query["camera"],
                            role="requested_history_rgb",
                            sha256=image_hash,
                        )
                    )
                    seen_views.add(image_hash)
        selections.append(
            dict(
                selection=query,
                status="ok" if result["image_path"] else "reuse",
                reader=result,
            )
        )
    return (
        dict(
            acknowledged_operations=records,
            selections=selections,
            through_ack=bound["event"]["step_id"],
            meaning="Every agent-selected ACK is retained; no automatic sampling, fixed frame count or outcome labels.",
        ),
        views,
        directory,
    )
