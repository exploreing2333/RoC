#!/usr/bin/env python3
"""Audit local imports, public configuration and the code-only release boundary."""

import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
ROOTS = {
    "event_trigger": ROOT / "event_trigger/src",
    "monitor": ROOT / "monitor/src",
    "policy": ROOT / "policy/src",
}
EXCLUDED = {".git", "dist", "build", "__pycache__", ".pytest_cache", ".ruff_cache"}


def release_files():
    roots = [
        "event_trigger",
        "docs",
        "tools",
        "tests",
        "monitor",
        "policy",
    ]
    paths = [
        ROOT / name
        for name in [
            "README.md",
            "LICENSE",
            "NOTICE.md",
            "pyproject.toml",
            ".gitignore",
        ]
    ]
    for name in roots:
        paths.extend(
            path
            for path in (ROOT / name).rglob("*")
            if path.is_file()
            and not any(
                part in EXCLUDED or part.endswith(".egg-info")
                for part in path.relative_to(ROOT).parts
            )
        )
    return sorted(set(paths))


def audit():
    errors = []
    for namespace, root in ROOTS.items():
        for path in (root / namespace).rglob("*.py"):
            text = path.read_text()
            if re.search(
                r"/home/[^/]+/|/root/|\b(?:v72|V72|press_button|pick_box_rby1|battery_try)\b",
                text,
            ):
                errors.append(
                    f"{path.relative_to(ROOT)}: private or task-specific identifier"
                )
            tree = ast.parse(text)
            for node in ast.walk(tree):
                for field in ("body", "orelse", "finalbody"):
                    statements = getattr(node, field, [])
                    if not isinstance(statements, list):
                        continue
                    for index, statement in enumerate(statements[:-1]):
                        if isinstance(
                            statement, (ast.Return, ast.Raise, ast.Break, ast.Continue)
                        ):
                            errors.append(
                                f"{path.relative_to(ROOT)}:{statements[index + 1].lineno}: unreachable code"
                            )
                            break
            current = path.relative_to(root).with_suffix("").parts
            parent = list(current[:-1])
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    name = node.module or ""
                    if node.level:
                        name = ".".join(
                            parent[: len(parent) - node.level + 1]
                            + ([name] if name else [])
                        )
                    names = [name]
                else:
                    continue
                for name in names:
                    head = name.split(".")[0]
                    if head in {
                        "fastwam",
                        "robometer",
                        "event_tragger",
                        "roc",
                        "experiments",
                        "TMD1",
                        "TMD2",
                        "TMD3",
                    }:
                        errors.append(
                            f"{path.relative_to(ROOT)}: external source-tree import {name}"
                        )
                    if head not in ROOTS:
                        continue
                    target = ROOTS[head].joinpath(*name.split("."))
                    if (
                        not target.with_suffix(".py").is_file()
                        and not (target / "__init__.py").is_file()
                    ):
                        errors.append(
                            f"{path.relative_to(ROOT)}: missing local module {name}"
                        )
    paths = release_files()
    for path in paths:
        if path.is_symlink() or path.suffix.lower() in {
            ".pt",
            ".pth",
            ".bin",
            ".ckpt",
            ".safetensors",
            ".onnx",
            ".pkl",
            ".pickle",
        }:
            errors.append(f"{path.relative_to(ROOT)}: bundled model/binary or symlink")
        if (
            path.suffix in {".json", ".yaml", ".yml"}
            and "configs" in path.parts
            or path.parent.name == "config"
        ):
            text = path.read_text()
            if re.search(
                r"/home/[^/]+/|/root/|press_button|pick_box|rby1|v72", text, re.I
            ):
                errors.append(f"{path.relative_to(ROOT)}: nonportable configuration")
    return dict(
        ok=not errors,
        files=len(paths),
        errors=errors,
        weights_bundled=any(
            p.suffix.lower()
            in {".pt", ".pth", ".bin", ".ckpt", ".safetensors", ".onnx"}
            for p in paths
        ),
        environment_adapters_bundled=False,
        license_status="Monitor upstream license file requires confirmation; see NOTICE.md",
    )


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)
