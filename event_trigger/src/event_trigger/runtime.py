"""Compose the hybrid controller and its phase tools."""

from pathlib import Path


def compose(*, entry=None):
    from .engine import episode_tools as adapter, routed_tools as routed

    if getattr(adapter, "_composition_installed", False):
        raise RuntimeError(
            "Controller composition is already installed; use run_episode for fresh episodes"
        )
    adapter._composition_installed = True
    if entry is not None:
        adapter.main = entry
    from .engine.grasp_mix import main

    main()
    return adapter


def inspect_composition():
    from .engine import episode_tools as adapter

    entry = adapter.main
    try:
        return compose(entry=lambda: None)
    finally:
        adapter.main = entry


def run_episode():
    """Install the controller once; construct fresh episode objects each call."""
    from .engine import episode_tools as adapter

    if not getattr(adapter, "_composition_installed", False):
        inspect_composition()
    return adapter.main()
