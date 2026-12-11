"""Hardware binding must precede native scene creation without patching SAPIEN."""

import sys
from types import SimpleNamespace
import pytest

from event_trigger.render_device import prepare, receipt


def test_unconfigured_binding_does_not_import_or_create_renderer(monkeypatch):
    monkeypatch.setitem(sys.modules, "sapien", None)
    assert prepare(None) is None
    assert receipt(None, None) is None


def test_explicit_device_uses_native_constructor_and_checks_actual_scene(monkeypatch):
    calls = []
    device = SimpleNamespace(
        is_cuda=lambda: True,
        can_render=lambda: True,
        pci_string="0000:d8:00.0",
        cuda_id=0,
        name="test-gpu",
    )
    renderer = object()

    def native(selected):
        calls.append(selected)
        return renderer

    monkeypatch.setitem(
        sys.modules,
        "sapien",
        SimpleNamespace(
            Device=lambda alias: device,
            pysapien=SimpleNamespace(render=SimpleNamespace(SapienRenderer=native)),
        ),
    )
    selected = prepare("cuda:0")
    assert calls == [device] and selected.renderer is renderer
    result = receipt(
        selected,
        SimpleNamespace(get_system=lambda name: SimpleNamespace(device=device)),
    )
    assert result["pci_string"] == "0000:d8:00.0"
    wrong = SimpleNamespace(pci_string="0000:d5:00.0", cuda_id=1)
    with pytest.raises(RuntimeError, match="differs"):
        receipt(
            selected,
            SimpleNamespace(get_system=lambda name: SimpleNamespace(device=wrong)),
        )


@pytest.mark.parametrize("alias", ["", " ", False])
def test_invalid_alias_fails_before_native_initialization(alias):
    with pytest.raises(ValueError, match="nonempty"):
        prepare(alias)


def test_cpu_device_cannot_silently_substitute_for_gpu(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sapien",
        SimpleNamespace(
            Device=lambda alias: SimpleNamespace(
                is_cuda=lambda: False, can_render=lambda: False
            )
        ),
    )
    with pytest.raises(ValueError, match="render-capable CUDA"):
        prepare("cpu")
