"""RGB identities for completed same-episode observations, never simulator queries."""

import hashlib
import io

from PIL import Image


def detail_source(bound, ack, camera):
    from .evidence_api import _inside, _load, _QueryError

    root = bound["root"]
    folder = _inside(root, root / f"episode/rollout/actor_rgb/ack_{ack:06d}")
    path = folder / "index.json"
    if not path.exists():
        raise _QueryError(
            "detail_not_recorded",
            "Actual detail RGB is unavailable for this ACK",
            ack=ack,
        )
    index = _load(path)
    episode = _load(bound["event"]["input_path"]).get("episode_id")
    if (
        index.get("protocol") != "actual_detail_rgb_v1"
        or index.get("episode_id") != episode
        or index.get("ack") != ack
        or index.get("complete") is not True
    ):
        raise _QueryError(
            "invalid_detail_record", "Detail RGB episode/ACK binding differs"
        )
    sources = [im for im in index["cameras"] if im["camera"] == camera]
    if len(sources) != 1:
        raise _QueryError("image_unavailable", "Detail camera is not unique")
    source = dict(sources[0])
    source["path"] = str(_inside(folder, source["path"]))
    source.update(
        stream="detail",
        capture_phase=index["capture_phase"],
        rendering=index["rendering"],
        physics_step=index["physics_step"],
        ack=ack,
    )
    return source


def decode(source, raw=None):
    from .evidence_api import _QueryError
    from pathlib import Path

    raw = Path(source["path"]).read_bytes() if raw is None else raw
    sha = hashlib.sha256(raw).hexdigest()
    if source.get("sha256") and source["sha256"] != sha:
        raise _QueryError(
            "image_changed", "Actual RGB no longer matches its recorded hash"
        )
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if "width" in source and im.size != (source["width"], source["height"]):
        raise _QueryError("image_changed", "Actual RGB dimensions changed")
    return im, dict(source, sha256=sha, width=im.width, height=im.height)
