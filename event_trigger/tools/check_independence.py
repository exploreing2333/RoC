#!/usr/bin/env python3
"""Verify owned source/resources and absence of legacy project imports."""

import argparse
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from event_trigger.integrity import check
    from event_trigger.validation import baseline_parity
    import event_trigger

    violations = []
    for path in Path(event_trigger.__file__).parent.rglob("*.py"):
        text = path.read_text()
        if re.search(r"/home/[^/]+/|/root/", text):
            violations.append(str(path) + ": machine path")
        for node in ast.walk(ast.parse(text)):
            names = (
                [n.name for n in node.names]
                if isinstance(node, ast.Import)
                else (
                    [node.module]
                    if isinstance(node, ast.ImportFrom) and node.module
                    else []
                )
            )
            if any(
                name.split(".")[0]
                in ("hybrid_policy", "gpt_hybrid_policy", "hybrid_rollout")
                for name in names
            ):
                violations.append(str(path) + ": legacy import")
    links = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_symlink()]
    weights = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file() and p.suffix in (".pt", ".pth", ".safetensors", ".ckpt")
    ]
    package, parity = check(), baseline_parity()
    result = dict(
        ok=not violations and not links and not weights and parity["ok"],
        source_violations=violations,
        symlinks=links,
        model_weights_bundled=weights,
        package=package,
        control_parity=parity,
        external_ports=[
            "System0",
            "System0.5",
            "environment",
            "Codex executable/authorized actor",
        ],
        environment_bundled=False,
        no_model_inference=True,
        no_simulation=True,
    )
    if args.report:
        target = args.report.resolve()
        if target.is_relative_to(ROOT):
            parser.error("Reports belong outside the source tree")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
