"""Bind the native rendering context before an official scene is constructed."""

from types import SimpleNamespace


def prepare(alias):
    if alias is None:
        return None
    if not isinstance(alias, str) or not alias.strip():
        raise ValueError("RMBENCH_RENDER_DEVICE requires a nonempty device alias")
    import sapien

    device = sapien.Device(alias)
    if not device.is_cuda() or not device.can_render():
        raise ValueError(
            "RMBENCH_RENDER_DEVICE must select a render-capable CUDA device"
        )
    # The deprecated Python wrapper discards device kwargs. Establish the
    # context through the supported native constructor before setup_demo.
    renderer = sapien.pysapien.render.SapienRenderer(device)
    return SimpleNamespace(alias=alias, device=device, renderer=renderer)


def receipt(selection, scene):
    if selection is None:
        return None
    actual = scene.get_system("render").device
    expected = selection.device
    if actual.pci_string != expected.pci_string or actual.cuda_id != expected.cuda_id:
        raise RuntimeError("Native scene renderer differs from RMBENCH_RENDER_DEVICE")
    return dict(
        requested=selection.alias,
        cuda_id=actual.cuda_id,
        pci_string=actual.pci_string,
        device_name=actual.name,
        native_scene_device_verified=True,
        official_task_source_unchanged=True,
    )
