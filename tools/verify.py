#!/usr/bin/env python3
"""Verify installed components and the complete offline test suite."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

RUNTIME_CHECK = """
import importlib
import json
import pkgutil
import event_trigger
import monitor
import policy
from event_trigger.integrity import check
from event_trigger.validation import baseline_parity

loaded = []
for package in (monitor, policy):
    for module in pkgutil.walk_packages(package.__path__, package.__name__ + '.'):
        importlib.import_module(module.name)
        loaded.append(module.name)
baseline = baseline_parity()
assert baseline['ok'], baseline
print(json.dumps(dict(
    event_trigger_version=event_trigger.__version__,
    integrity=check(),
    imported_model_modules=len(loaded),
    package_paths={package.__name__: package.__file__
                   for package in (event_trigger, monitor, policy)},
), indent=2))
"""


def main():
    environment = dict(
        os.environ, PYTHONDONTWRITEBYTECODE="1", USE_TF="0", USE_FLAX="0"
    )
    environment.pop("PYTHONPATH", None)
    commands = [
        ("Release audit", [sys.executable, str(ROOT / "tools/check_release.py")]),
        ("Installed components", [sys.executable, "-I", "-c", RUNTIME_CHECK]),
        (
            "Offline tests",
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        ),
    ]
    for name, command in commands:
        print(f"{name}:", flush=True)
        result = subprocess.run(command, cwd=ROOT, env=environment)
        if result.returncode:
            return result.returncode
    print("All offline checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
