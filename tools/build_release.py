#!/usr/bin/env python3
"""Build a source-only archive after the static release audit succeeds."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from check_release import ROOT, audit, release_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.is_relative_to(ROOT):
        parser.error("Release outputs must be outside the source tree")
    report = audit()
    if not report["ok"]:
        raise RuntimeError(json.dumps(report, indent=2))
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "RoC-1.4.115-source.tar.gz"
    with tarfile.open(archive, "w:gz") as target:
        for path in release_files():
            target.add(
                path, arcname=str(Path("RoC") / path.relative_to(ROOT)), recursive=False
            )
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (output / (archive.name + ".sha256")).write_text(f"{digest}  {archive.name}\n")
    print(
        json.dumps(
            dict(
                archive=str(archive),
                sha256=digest,
                files=report["files"],
                license_status=report["license_status"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
