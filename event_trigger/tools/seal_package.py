#!/usr/bin/env python3
"""Regenerate controller resource manifests after reviewed source changes."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOURCE_DIRS = ("skills", "config", "docs", "licenses", "bin", "tools", "tests")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(root):
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix not in (".pyc", ".pyo")
        and not any(
            part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info")
            for part in p.relative_to(root).parts
        )
    ]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    skill = ROOT / "skills/hybrid-policy"
    prompt = ROOT / "assets/prompt_integrity.json"
    save(
        prompt,
        dict(
            schema="hybrid-policy.prompt-integrity.v2",
            skill_root="skills/hybrid-policy",
            resource_count=len(files(skill)),
            files=[
                dict(path=str(p.relative_to(skill)), sha256=sha(p))
                for p in files(skill)
            ],
        ),
    )
    source = files(ROOT / "src/event_trigger")
    protected = [p for p in source if p.suffix == ".py"] + files(skill)
    records = [dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in protected]
    save(
        ROOT / "docs/CONTROL_BASELINE.json",
        dict(
            baseline="event_trigger-1.4.115",
            baseline_snapshot_sha256=hashlib.sha256(
                json.dumps(records, sort_keys=True).encode()
            ).hexdigest(),
            files=records,
            packaging_changes=[
                "Public module names and external environment factory",
                "No benchmark adapters or bundled model weights",
            ],
        ),
    )
    modules = []
    for path in source:
        if path.suffix != ".py":
            continue
        tree = ast.parse(path.read_text())
        modules.append(
            dict(
                module=".".join(path.relative_to(ROOT / "src").with_suffix("").parts),
                file=str(path.relative_to(ROOT)),
                classes=[n.name for n in tree.body if isinstance(n, ast.ClassDef)],
                functions=[n.name for n in tree.body if isinstance(n, ast.FunctionDef)],
            )
        )
    save(ROOT / "docs/EXECUTION_COMPONENTS.json", dict(modules=modules))
    metadata = ROOT / "pyproject.toml"
    manifest_path = ROOT / "docs/PACKAGE_CONTENTS.json"
    resources = [p for name in RESOURCE_DIRS for p in files(ROOT / name)]
    resources += [
        ROOT / name
        for name in ("README.md", "LICENSE", "NOTICE.md", ".gitignore")
        if (ROOT / name).is_file()
    ]
    resources += [prompt, manifest_path, metadata]
    resources = sorted(set(resources))
    groups = {}
    for path in resources:
        rel = path.relative_to(ROOT)
        groups.setdefault(str(Path("share/event-trigger") / rel.parent), []).append(
            str(rel)
        )
    text = metadata.read_text().split("[tool.setuptools.data-files]")[0].rstrip()
    text += "\n\n[tool.setuptools.data-files]\n"
    text += "".join(
        json.dumps(dest) + " = " + json.dumps(paths) + "\n"
        for dest, paths in sorted(groups.items())
    )
    metadata.write_text(text)
    packaged = sorted(set(source + resources) - {manifest_path})
    save(
        manifest_path,
        dict(
            schema="hybrid-policy.package.v2",
            external_components=[
                "policy checkpoint",
                "monitor checkpoint",
                "environment",
                "actor runtime",
            ],
            runtime_outputs_bundled=False,
            files=[
                dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in packaged
            ],
        ),
    )
    print(json.dumps(dict(packaged_files=len(packaged), protected_files=len(records))))


if __name__ == "__main__":
    main()
