"""Independent frozen files backed by immutable, content-addressed assets.

Only large packaged scene assets share storage. Source files, configuration and
episode observations are copied normally. A frozen file remains usable after
the store or original source disappears; it is never a symlink or import path.
"""

import errno
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import uuid


SUFFIXES = frozenset(
    (
        ".stl",
        ".obj",
        ".dae",
        ".glb",
        ".gltf",
        ".ply",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tga",
    )
)
MIN_BYTES = 65536


def shared_store():
    """One external immutable store across campaigns, releases and episodes."""
    from .paths import PROJECT_ROOT

    configured = os.environ.get("EVENT_TRIGGER_ASSET_STORE")
    store = (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".cache/hybrid-policy/scene-assets"
    ).resolve()
    if store.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("Immutable asset store must stay outside the source tree")
    return store


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(data)
    return value.hexdigest()


def copier(source_root, store):
    assets = Path(source_root).resolve() / "vendor/environment"
    store = Path(store)

    def copy_file(source, destination):
        source = Path(source)
        if (
            not source.resolve().is_relative_to(assets)
            or source.suffix.lower() not in SUFFIXES
            or source.stat().st_size < MIN_BYTES
        ):
            return shutil.copy2(source, destination)
        sha = digest(source)
        directory = store / "sha256" / sha[:2]
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / sha
        with (store / "store.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file() or digest(target) != sha:
                temporary = directory / (".pending-" + uuid.uuid4().hex)
                try:
                    shutil.copy2(source, temporary)
                    if digest(temporary) != sha:
                        raise RuntimeError("Packaged asset changed while freezing")
                    temporary.chmod(0o444)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
            try:
                os.link(target, destination)
            except OSError as error:
                if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                    raise
                return shutil.copy2(source, destination)
        return str(destination)

    return copy_file
