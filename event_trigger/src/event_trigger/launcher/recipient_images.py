"""Exact image reuse after proved transport to one worker/context only."""

import fcntl
import hashlib
import json
from pathlib import Path

from .local_channel import atomic


def directory(root, worker, generation, epoch):
    from .delegation import worker_directory

    return worker_directory(root, worker) / "evidence" / f"context_{generation}_{epoch}"


def receipts(root, worker, generation, epoch, episode):
    path = directory(root, worker, generation, epoch) / "context/image_receipts.json"
    value = json.loads(path.read_text()) if path.is_file() else {}
    if (
        not episode
        or value.get("episode_id") != episode
        or value.get("generation") != f"{generation}:{epoch}"
    ):
        return {}
    return value


def key(camera, digest):
    return json.dumps([camera, digest], separators=(",", ":"))


def select(root, worker, generation, epoch, episode, images):
    known = receipts(root, worker, generation, epoch, episode).get("references", {})
    fresh, reused = [], []
    for item in images:
        digest = hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
        reference = known.get(key(item.get("camera"), digest))
        if reference is None:
            fresh.append(item)
        else:
            reused.append(dict(item, sha256=digest, prior_delivery=reference))
    return fresh, reused


def commit(
    root,
    worker,
    generation,
    epoch,
    episode,
    *,
    images=(),
    representations=(),
    references=None,
):
    """Call only after complete exact public text/image transport is verified."""
    if not episode:
        return
    context = directory(root, worker, generation, epoch) / "context"
    context.mkdir(parents=True, exist_ok=True)
    with (context / "image_receipts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = receipts(root, worker, generation, epoch, episode)
        seen = set(map(tuple, old.get("images", []))) | set(images)
        represented = set(old.get("representations", [])) | set(representations)
        refs = dict(old.get("references", {}))
        for name, reference in (references or {}).items():
            refs.setdefault(name, reference)  # Retain the first proved delivery.
        atomic(
            context / "image_receipts.json",
            dict(
                episode_id=episode,
                generation=f"{generation}:{epoch}",
                images=[list(item) for item in sorted(seen)],
                representations=sorted(represented),
                references=refs,
            ),
        )


def verify_reuse(root, worker, generation, epoch, episode, reused):
    known = receipts(root, worker, generation, epoch, episode).get("references", {})
    for item in reused:
        if (
            hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
            != item["sha256"]
            or known.get(key(item.get("camera"), item["sha256"]))
            != item["prior_delivery"]
        ):
            raise ValueError(
                "Reused image has no matching proved recipient/context delivery"
            )
