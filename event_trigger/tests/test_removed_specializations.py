"""Retired controls fail before model loading or physical execution."""

from types import SimpleNamespace
from pathlib import Path

import pytest

from event_trigger import bindings
from event_trigger.adapters.policy import create_system0
from event_trigger.engine.episode_tools import EpisodeTools, InputError, tool_specs


def test_removed_provider_and_distance_options_fail_before_loading():
    with pytest.raises(ValueError, match="standard monitor"):
        create_system0(dict(system05_protocol="auxiliary_press_event"))
    with pytest.raises(ValueError, match="press_depth_extension was removed"):
        bindings.configure(
            dict(press_depth_extension=dict(enabled=True, distance_m=0.002))
        )


def test_legacy_probe_is_rejected_at_host_boundary():
    host = object.__new__(EpisodeTools)
    host.phase = "act"
    host.observation_path = Path("/synthetic/observation.json")
    host.session = SimpleNamespace(request_id="current")
    with pytest.raises(InputError, match="Unknown fields"):
        host.act(
            str(host.observation_path),
            dict(
                mode="approve",
                request_id="current",
                press_probe=dict(points=[0, 0, 1, 1], return_required=True),
            ),
        )
    schema = tool_specs()[1]["inputSchema"]["properties"]["response"]
    assert "press_probe" not in schema["properties"]
