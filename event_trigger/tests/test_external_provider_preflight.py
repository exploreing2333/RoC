"""Custom factories must not inherit Policy resources or instantiate on preflight."""

import json
import sys
from types import ModuleType

from event_trigger.validation import validate


def test_generic_provider_preflight_needs_no_policy_paths(tmp_path, monkeypatch):
    provider = ModuleType("external_fixture")

    def forbidden(*args, **kwargs):
        raise AssertionError("Preflight must not construct models or scenes")

    provider.model = provider.environment = forbidden
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    config = tmp_path / "provider.json"
    config.write_text(
        json.dumps(
            dict(
                system0=dict(factory="external_fixture:model"),
                system05=dict(factory="event_trigger.bindings:attached_system05"),
                environment=dict(factory="external_fixture:environment"),
            )
        )
    )
    result = validate(config=config, synthetic=False)
    assert result["ok"], result["failures"]
    assert result["external_resources"] == {}
    assert result["external_models_initialized"] is False
    assert result["environment"] == dict(bundled=False, initialized=False)
