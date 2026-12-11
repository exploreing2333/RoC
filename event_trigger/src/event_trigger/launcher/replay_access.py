"""Production evidence dispatch on copied past RGB, without a native host."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

from event_trigger.paths import PROJECT_ROOT
from event_trigger.history_io import read_transitions
from .local_channel import atomic
from .evidence_api import _normalize, _dispatch, _QueryError, _encoded, MAX_DATA_BYTES
from .history_access import FIELDS, MAX_PIXELS


def read(path):
    return json.loads(Path(path).read_text())


def workspace(root, maximum, normalized):
    source = Path(read(root / "manifest.json")["source_run"]).resolve()
    target = root / "history"
    view = read(root / "view.json")
    episode = view["input"]["episode_id"]
    manifest = source / "episode/rollout/experience/manifest.json"
    original = read(manifest) if manifest.exists() else dict(transitions=[])
    if original.get("episode_id") not in (None, episode):
        raise ValueError("Cross-episode replay history")
    requests = normalized["requests"] if normalized["kind"] == "batch" else [normalized]
    wanted = {
        step for r in requests for q in r.get("queries", []) for step in q["steps"]
    }
    substeps = {
        step
        for r in requests
        if r["kind"] == "substeps" or r.get("stream") == "substeps"
        for q in r.get("queries", [])
        for step in q["steps"]
    }
    details = {
        step
        for r in requests
        if r.get("stream") == "detail"
        for q in r.get("queries", [])
        for step in q["steps"]
    }
    rows = []
    for original_row in read_transitions(manifest):
        ack = original_row["after_step_id"]
        if ack > maximum:
            continue
        row = {k: deepcopy(v) for k, v in original_row.items() if k in FIELDS}
        row["after_images"] = []
        for image in original_row.get("after_images", []):
            path = Path(image["path"]).resolve()
            if not path.is_relative_to(source):
                raise ValueError("Cross-episode replay RGB")
            dest = target / "rgb" / str(ack) / (image["camera"] + ".png")
            if ack in wanted and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            row["after_images"].append(dict(camera=image["camera"], path=str(dest)))
        rows.append(row)
    for ack in substeps:
        path = source / f"episode/rollout/substep_rgb/ack_{ack:06d}.zip"
        dest = target / f"episode/rollout/substep_rgb/ack_{ack:06d}.zip"
        if path.exists() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    for ack in details:
        directory = source / f"episode/rollout/actor_rgb/ack_{ack:06d}"
        dest = target / f"episode/rollout/actor_rgb/ack_{ack:06d}"
        if (directory / "index.json").exists() and not (dest / "index.json").exists():
            index = read(directory / "index.json")
            dest.mkdir(parents=True, exist_ok=True)
            for image in index["cameras"]:
                path = Path(image["path"]).resolve()
                if not path.is_relative_to(directory.resolve()):
                    raise ValueError("Cross-episode detail RGB")
                copied = dest / (image["camera"] + ".png")
                shutil.copyfile(path, copied)
                image["path"] = str(copied)
            atomic(dest / "index.json", index)
    # Coverage is derived from recorded files at/before this review, never final
    # run counters, later recording errors or future image metadata.
    recorded = [
        r["after_step_id"]
        for r in rows
        if (
            source / f"episode/rollout/substep_rgb/ack_{r['after_step_id']:06d}.zip"
        ).exists()
    ]
    if recorded:
        atomic(
            target / "episode/rollout/substep_rgb/status.json",
            dict(recording=None, last_published_ack=max(recorded)),
        )
    if any(
        (
            source
            / f"episode/rollout/actor_rgb/ack_{r['after_step_id']:06d}/index.json"
        ).exists()
        for r in rows
    ):
        atomic(
            target / "episode/rollout/actor_rgb/status.json",
            dict(recording=None, cadence="recorded past ACK observations"),
        )
    atomic(
        target / "episode/rollout/experience/manifest.json",
        dict(episode_id=episode, transitions=rows),
    )
    atomic(
        target / "episode/rollout/latest.json",
        dict(episode_id=episode, step_id=maximum),
    )
    atomic(target / "input.json", dict(episode_id=episode))
    if not (target / "episode/agent").exists():
        shutil.copytree(PROJECT_ROOT / "skills/hybrid-policy", target / "episode/agent")
    for r in requests:
        if r["kind"] == "record":
            dest = target / "delegation/memory" / (r["record_id"] + ".json")
            original = source / "delegation/memory" / dest.name
            if not dest.exists() and original.exists():
                record = read(original)
                at = record.get(
                    "at_ack",
                    (record.get("acknowledged_operation") or {}).get("end_step"),
                )
                if type(at) is int and at <= maximum:
                    atomic(dest, record)
    return dict(
        root=target,
        event=dict(step_id=maximum, input_path=str(target / "input.json")),
        worker="worker-0000",
        generation=0,
        epoch=0,
        view=view,
        schema=read(root / "schema.json"),
    )


def query(root, request):
    from PIL import Image

    root = Path(root)
    start = perf_counter()
    maximum = read(root / "snapshot.json")["replay"]["step_id"]
    evidence = dict(
        status="ok",
        read_only=True,
        physical_dispatch=False,
        decision_staged=False,
        review_preserved=True,
    )
    try:
        normalized = _normalize(request, maximum)
        context = workspace(root, maximum, normalized)
        request_id = (
            "replay-" + hashlib.sha256(_encoded(normalized).encode()).hexdigest()[:24]
        )
        data, images, _, status = _dispatch(context, normalized, request_id)
        evidence["status"] = status
        result = dict(
            evidence=evidence,
            data=data,
            view_images=images,
            delivery=dict(protocol="readonly_replay_v1", complete=True, ready=True),
        )
        pixels = 0
        for image in images:
            with Image.open(image["path"]) as im:
                pixels += im.width * im.height
        size = len(_encoded(result).encode())
        if pixels > MAX_PIXELS or size > MAX_DATA_BYTES:
            raise _QueryError(
                "response_too_large",
                "Select detail within the complete output capacity; no partial delivery",
                estimated_pixels=pixels,
                capacity_pixels=MAX_PIXELS,
                estimated_text_bytes=size,
                capacity_text_bytes=MAX_DATA_BYTES,
            )
    except _QueryError as error:
        result = dict(
            evidence=dict(
                evidence,
                status="error",
                error=dict(code=error.code, message=str(error), **error.details),
            ),
            data=None,
            view_images=[],
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = dict(
            evidence=dict(
                evidence,
                status="error",
                error=dict(
                    code="evidence_unavailable",
                    error_type=type(error).__name__,
                    message=str(error),
                ),
            ),
            data=None,
            view_images=[],
        )
    with (root / "queries.jsonl").open("a") as log:
        log.write(
            _encoded(
                dict(
                    request=request,
                    result_status=result["evidence"]["status"],
                    compute_seconds=round(perf_counter() - start, 6),
                    response_bytes=len(_encoded(result).encode()),
                    image_count=len(result["view_images"]),
                    error=result["evidence"].get("error"),
                )
            )
            + "\n"
        )
    return result
