import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from synthetic_substeps import CAMERAS


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_raster_sensor_copies_native_views_without_touching_ack_renderer(
    monkeypatch, scale
):
    import sys
    from event_trigger.rgb_cameras import NativeRGB

    calls = []

    class Sensor:
        width = 5
        height = 4
        near = 0.1
        far = 10.0
        fx = 3.0
        fy = 4.0
        cx = 2.0
        cy = 2.0
        skew = 0.0

        def get_global_pose(self):
            return "actual_camera_pose"

    class View:
        def __init__(self, w, h, shader):
            assert (w, h) == (5 * scale, 4 * scale) and shader.endswith(
                "/vulkan_shader/default"
            )

        def set_perspective_parameters(self, *values):
            assert values == (
                0.1,
                10.0,
                3.0 * scale,
                4.0 * scale,
                2.0 * scale,
                2.0 * scale,
                0.0,
            )

        def take_picture(self):
            calls.append("rgb_picture")

        def get_picture(self, name):
            assert name == "Color"
            return np.full((4 * scale, 5 * scale, 4), 0.5)

    class Entity:
        def add_component(self, view):
            view.entity = self

        def set_pose(self, pose):
            assert pose == "actual_camera_pose"

    monkeypatch.setitem(
        sys.modules,
        "sapien",
        SimpleNamespace(
            __file__="/native/sapien/__init__.py",
            Entity=Entity,
            render=SimpleNamespace(RenderCameraComponent=View),
        ),
    )
    scene = SimpleNamespace(
        add_entity=lambda entity: calls.append("rgb_entity"),
        update_render=lambda: calls.append("render"),
    )
    sensors = SimpleNamespace(
        static_camera_list=[Sensor()],
        head_camera_id=0,
        left_camera=Sensor(),
        right_camera=Sensor(),
    )
    reader = NativeRGB(scene, sensors, scale=scale)
    rgb = reader.capture()
    assert (
        tuple(rgb) == CAMERAS
        and calls == ["rgb_entity"] * 3 + ["render"] + ["rgb_picture"] * 3
    )
    assert all(
        im.shape == (4 * scale, 5 * scale, 3)
        and im.dtype == np.uint8
        and (im == 127).all()
        for im in rgb.values()
    )
