"""Verify the sealed standalone package, without loading external backends."""

import hashlib
import json
from pathlib import Path

from .paths import PROJECT_ROOT


def package_file(relative):
    prefix = "src/event_trigger/"
    if relative.startswith(prefix):
        return Path(__file__).resolve().parent / relative[len(prefix) :]
    return PROJECT_ROOT / relative


def check():
    path = PROJECT_ROOT / "docs/PACKAGE_CONTENTS.json"
    manifest = json.loads(path.read_text())
    failures = []
    for item in manifest["files"]:
        file = package_file(item["path"])
        if not file.is_file():
            failures.append(dict(path=item["path"], error="missing"))
        elif hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]:
            failures.append(dict(path=item["path"], error="changed"))
    if failures:
        raise RuntimeError("Package integrity mismatch: " + json.dumps(failures))
    return dict(
        package="event_trigger",
        verified_files=len(manifest["files"]),
        package_integrity_verified=True,
        skills_bundled=True,
        external_components=manifest["external_components"],
        runtime_outputs_bundled=False,
    )
