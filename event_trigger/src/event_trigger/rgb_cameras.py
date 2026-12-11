"""Fast native RGB views for already executed physics, without task state.

Separate raster color cameras copy the existing sensor views. The native ACK
ray tracers and their configuration are never changed. No physics or score API
is called, and camera parameters stay inside this observer.
"""

from pathlib import Path

import numpy as np


class NativeRGB:
    def __init__(self, scene, sensors, scale=1):
        if type(scale) is not int or not 1 <= scale <= 4:
            raise ValueError("RGB scale must be an integer from 1 to 4")
        import sapien

        self.scene = scene
        self.sources = {
            "cam_high": sensors.static_camera_list[sensors.head_camera_id],
            "cam_left_wrist": sensors.left_camera,
            "cam_right_wrist": sensors.right_camera,
        }
        shader = str(Path(sapien.__file__).parent / "vulkan_shader/default")
        self.views = {}
        for name, source in self.sources.items():
            view = sapien.render.RenderCameraComponent(
                source.width * scale, source.height * scale, shader
            )
            view.set_perspective_parameters(
                source.near,
                source.far,
                source.fx * scale,
                source.fy * scale,
                source.cx * scale,
                source.cy * scale,
                source.skew * scale,
            )
            entity = sapien.Entity()
            entity.name = "_hybrid_readonly_" + name
            entity.add_component(view)
            entity.set_pose(source.get_global_pose())
            scene.add_entity(entity)
            self.views[name] = view

    def capture(self):
        for name, view in self.views.items():
            view.entity.set_pose(self.sources[name].get_global_pose())
        self.scene.update_render()
        for view in self.views.values():
            view.take_picture()
        return {
            name: (view.get_picture("Color")[..., :3] * 255)
            .clip(0, 255)
            .astype(np.uint8)
            for name, view in self.views.items()
        }
