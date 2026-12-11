"""Select a run's source tree without recursively relaunching an installed wheel."""

import os
from pathlib import Path
import subprocess
import sys

from event_trigger.paths import PROJECT_ROOT


def import_root(root):
    root = Path(root).resolve()
    source = root / "src"
    if source.is_dir():
        return source
    if root == PROJECT_ROOT.resolve():
        return Path(__file__).resolve().parents[2]
    raise FileNotFoundError(f"Controller source is missing under {root}")


def ensure_source(root, arguments):
    root = Path(root).resolve()
    if Path(__file__).resolve().is_relative_to(root):
        return
    if root == PROJECT_ROOT.resolve():
        from event_trigger.integrity import check

        check()
        return
    source = import_root(root)
    if not (source / "event_trigger/launcher/cli.py").is_file():
        raise FileNotFoundError(f"Controller source is missing under {root}")
    if os.environ.get("EVENT_TRIGGER_SOURCE_ENTRY") == str(root):
        raise RuntimeError(f"The configured controller source was not imported: {root}")
    environment = dict(
        os.environ,
        PYTHONPATH=str(source),
        EVENT_TRIGGER_SOURCE_ENTRY=str(root),
    )
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "event_trigger.launcher.cli", *arguments],
            env=environment,
        )
    )
