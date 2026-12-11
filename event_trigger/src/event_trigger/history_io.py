"""Episode-local immutable RGB storage and incremental execution journals."""

import errno
import hashlib
import json
import os
import shutil
from pathlib import Path
from time import monotonic

import imageio.v2 as imageio
import numpy as np


class FrameStore:
    def __init__(self, root):
        self.root = Path(root)
        self.stats = dict(image_references=0, png_encodes=0, image_write_seconds=0.0)

    def link(self, path, pixels):
        started = monotonic()
        pixels = np.ascontiguousarray(pixels)
        digest = hashlib.sha256()
        digest.update(str((pixels.shape, pixels.dtype.str)).encode("ascii"))
        digest.update(pixels.data)
        blob = self.root / (digest.hexdigest() + ".png")
        self.root.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            pending = blob.with_suffix(".pending")
            imageio.imwrite(pending, pixels, format="PNG", compress_level=1)
            pending.replace(blob)
            self.stats["png_encodes"] += 1
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(blob, path)
        except FileExistsError:
            # Repeated publication must never replace a historical image.
            if (
                not os.path.samefile(blob, path)
                and blob.read_bytes() != path.read_bytes()
            ):
                raise RuntimeError(f"Historical RGB path changed: {path}")
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                raise
            shutil.copyfile(blob, path)
        self.stats["image_references"] += 1
        self.stats["image_write_seconds"] += monotonic() - started


def append_record(path, record):
    """Close each append before returning an ACK; no episode-size rewrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)

    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                record, ensure_ascii=False, separators=(",", ":"), default=encode
            )
            + "\n"
        )


def read_transitions(manifest):
    """Read committed ACKs during execution, or a completed/older snapshot."""
    manifest = Path(manifest)
    journal = manifest.with_name("transitions.jsonl")
    snapshot = (
        json.loads(manifest.read_text(encoding="utf-8")).get("transitions", [])
        if manifest.is_file()
        else []
    )
    if journal.is_file():
        rows = []
        with journal.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # An in-progress final append is not committed.
                rows.append(json.loads(line))
        overlap = min(len(snapshot), len(rows))
        if snapshot[:overlap] != rows[:overlap]:
            raise RuntimeError("Execution journal and snapshot disagree")
        # Cleanup can recover an ACK in the snapshot after a failed/partial
        # append. During normal execution, the journal is the newer source.
        return rows if len(rows) >= len(snapshot) else snapshot
    return snapshot


def copy_episode_tree(source, destination):
    """Copy an episode while retaining its internal immutable RGB hardlinks."""
    copied = {}

    def copy_file(src, dst):
        stat = os.stat(src)
        key = stat.st_dev, stat.st_ino
        previous = copied.get(key) if stat.st_nlink > 1 else None
        if previous is None:
            result = shutil.copy2(src, dst)
            copied[key] = dst
            return result
        Path(dst).unlink(missing_ok=True)
        try:
            os.link(previous, dst)
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                raise
            shutil.copy2(src, dst)
        return dst

    return shutil.copytree(
        source, destination, dirs_exist_ok=True, copy_function=copy_file
    )
