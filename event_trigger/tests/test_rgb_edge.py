"""RGB effects do not inherit tool motion, hidden outcomes or other stages."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from event_trigger.engine.rgb_edge import Boundary


def scene(shift=0.0, colors=((0.8, 0.12, 0.07), (0.3, 0.3, 0.3))):
    amount = np.clip(30.3 + shift - np.arange(80), 0, 1)[:, None, None]
    return np.broadcast_to(
        amount * colors[0] + (1 - amount) * colors[1], (80, 64, 3)
    ).copy()


POINTS = [30 / 63, 24 / 79, 30 / 63, 38 / 79]


class RGBEdgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_occlusion_and_low_contrast_are_unknown_not_zero(self):
        boundary = Boundary(scene(), POINTS)
        occluded = scene()
        occluded[18:40, 24:37] = 0.01
        self.assertIsNone(boundary.measure(occluded))
        self.assertIsNone(boundary.measure(scene()[:60]))
        with self.assertRaises(ValueError):
            Boundary(np.full((80, 64, 3), 0.3), POINTS)

    def test_visible_parallel_lines_can_survive_local_finger_occlusion(self):
        boundary = Boundary(scene(), POINTS)
        obscured = scene(0.8)
        obscured[18:40, 26:30] = 0.01
        result = boundary.measure(obscured)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0], 0.8, delta=0.08)

    def test_one_edge_outlier_does_not_hide_consistent_visible_motion(self):
        boundary = Boundary(scene(), POINTS)
        obscured = scene(0.8)
        obscured[18:40, 26:32] = 0.01
        obscured[:, 34] = scene(1.7)[:, 34]
        displacement, uncertainty = boundary.measure(obscured)
        self.assertAlmostEqual(displacement, 0.8, delta=0.08)
        self.assertGreater(displacement, 2 * uncertainty)

    def test_near_edge_pointing_can_find_adjacent_support_but_not_a_distant_feature(
        self,
    ):
        # Endpoint at y=29 still lies on the target; half-span extension reaches
        # the adjacent support without searching for an object elsewhere.
        points = [30 / 63, 22 / 79, 30 / 63, 29 / 79]
        boundary = Boundary(scene(), points)
        self.assertGreater(boundary.measure(scene(0.8))[0], 0.6)
        distant = np.full((80, 64, 3), [0.8, 0.12, 0.07])
        distant[45:] = [0.3, 0.3, 0.3]
        with self.assertRaises(ValueError):
            Boundary(distant, points)

    def test_hidden_interior_endpoint_does_not_hide_a_visible_static_or_moving_edge(
        self,
    ):
        boundary = Boundary(scene(), POINTS)
        for shift in (0.0, 0.8):
            with self.subTest(shift=shift):
                obscured = scene(shift)
                obscured[20:27, 25:36] = 0.01
                result = boundary.measure(obscured)
                self.assertIsNotNone(result)
                self.assertAlmostEqual(result[0], shift, delta=0.08)

    def test_finger_covering_the_boundary_is_unknown_even_with_visible_endpoints(self):
        boundary = Boundary(scene(), POINTS)
        obscured = scene(0.8)
        obscured[29:35, 25:36] = 0.01
        self.assertIsNone(boundary.measure(obscured))

    def test_color_identity_and_uniform_brightness_do_not_define_the_task(self):
        for colors in [
            ((0.1, 0.8, 0.1), (0.3, 0.3, 0.3)),
            ((0.1, 0.2, 0.8), (0.5, 0.4, 0.1)),
        ]:
            boundary = Boundary(scene(colors=colors), POINTS)
            self.assertAlmostEqual(
                boundary.measure(scene(0.8, colors) * 0.8)[0], 0.8, delta=0.08
            )

    def test_neutral_support_boundary_survives_gain_offset_and_subpixel_motion(self):
        colors = ((0.35, 0.35, 0.35), (0.9, 0.9, 0.9))
        boundary = Boundary(scene(colors=colors), POINTS)
        self.assertEqual(boundary.feature_mode, "luminance")
        for gain, offset in [(1.0, 0.0), (0.8, 0.03), (0.65, 0.1)]:
            with self.subTest(gain=gain, offset=offset):
                self.assertAlmostEqual(
                    boundary.measure(scene(0.8, colors) * gain + offset)[0],
                    0.8,
                    delta=0.08,
                )
                self.assertAlmostEqual(
                    boundary.measure(scene(0.0, colors) * gain + offset)[0],
                    0.0,
                    delta=0.06,
                )

    def test_neutral_boundary_occlusion_is_not_a_measured_static_or_moving_edge(self):
        colors = ((0.35, 0.35, 0.35), (0.9, 0.9, 0.9))
        boundary = Boundary(scene(colors=colors), POINTS)
        rgb = scene(0.8, colors)
        rgb[29:35, 25:36] = 0.01
        self.assertIsNone(boundary.measure(rgb))

    def test_same_hue_shading_is_not_reinterpreted_as_a_neutral_material_edge(self):
        with self.assertRaises(ValueError):
            Boundary(scene(colors=((0.8, 0.2, 0.1), (0.4, 0.1, 0.05))), POINTS)
