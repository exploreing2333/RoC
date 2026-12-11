"""A declared RGB boundary, measured only in acknowledged fixed-view images.

No object identities, segmentation, calibration, physical thresholds or task
state enter this measurement. A missing/occluded edge is unknown, not zero.
"""

import math

import numpy as np


def _sample(rgb, xy):
    height, width = rgb.shape[:2]
    if (
        np.any(xy < 0)
        or np.any(xy[..., 0] >= width - 1)
        or np.any(xy[..., 1] >= height - 1)
    ):
        raise ValueError("edge probe is outside image")
    low = np.floor(xy).astype(int)
    fraction = xy - low
    x, y = low[..., 0], low[..., 1]
    fx, fy = fraction[..., 0, None], fraction[..., 1, None]
    return (1 - fy) * ((1 - fx) * rgb[y, x] + fx * rgb[y, x + 1]) + fy * (
        (1 - fx) * rgb[y + 1, x] + fx * rgb[y + 1, x + 1]
    )


class Boundary:
    """Parallel scans of a single target-to-support color boundary."""

    def __init__(self, reference, points, *, _allow_extension=True):
        self.shape = reference.shape
        height, width = reference.shape[:2]
        start, end = np.asarray(points).reshape(2, 2) * [width - 1, height - 1]
        vector = end - start
        self.length = float(np.linalg.norm(vector))
        if self.length < 5 or self.length > min(width, height) / 3:
            raise ValueError("choose nearby interior points across one visible edge")
        direction = vector / self.length
        perpendicular = np.array([-direction[1], direction[0]])
        self.distances = np.linspace(0, self.length, math.ceil(self.length) + 1)
        self.xy = (
            start
            + self.distances[None, :, None] * direction
            + np.arange(-4, 5)[:, None, None] * perpendicular
        )
        samples = _sample(reference, self.xy)
        self.end_rgb = np.median(samples[:, [0, -1]], axis=0)
        colors = samples / np.maximum(samples.sum(axis=-1, keepdims=True), 1e-6)
        self.a, self.b = np.median(colors[:, [0, -1]], axis=0)
        self.feature_mode = "chromatic"
        self.vector = self.a - self.b
        self.contrast = float(self.vector @ self.vector)
        # Chromatic normalization deliberately removes brightness. That also
        # makes a gray fixed support and a white table indistinguishable. Use
        # luminance for neutral materials, not for shading on a colored target.
        neutral = max(float(np.ptp(self.a)), float(np.ptp(self.b))) < 0.08
        levels = self.end_rgb.mean(axis=-1)
        if self.contrast < 0.01 and neutral and abs(levels[0] - levels[1]) >= 0.04:
            self.feature_mode = "luminance"
            self.a, self.b = levels[0:1], levels[1:2]
            self.vector = self.a - self.b
            self.contrast = float(self.vector @ self.vector)
        minimum_contrast = 0.04**2 if self.feature_mode == "luminance" else 0.01
        if self.contrast < minimum_contrast and _allow_extension:
            # Approximate pointing may leave the support endpoint just inside
            # the target. Search only another half-span on the declared ray,
            # not elsewhere in the scene; retain the same target interior.
            extended = (end + 0.5 * vector) / [width - 1, height - 1]
            if np.all((0 <= extended) & (extended <= 1)):
                refined = Boundary(
                    reference, [*points[:2], *extended], _allow_extension=False
                )
                self.__dict__.update(refined.__dict__)
                return
        if self.contrast < minimum_contrast or np.min(self.end_rgb.sum(axis=-1)) < 0.08:
            raise ValueError("edge lacks reliable visible color contrast")
        self.feature_tolerance = (
            0.4 * abs(float(self.a[0] - self.b[0]))
            if self.feature_mode == "luminance"
            else 0.12
        )
        self.reference = self.locate(reference)
        if np.count_nonzero(np.isfinite(self.reference)) < 3:
            raise ValueError("reference edge is ambiguous or occluded")

    def _features(self, samples):
        if self.feature_mode == "chromatic":
            return samples / np.maximum(samples.sum(axis=-1, keepdims=True), 1e-6)
        values = samples.mean(axis=-1, keepdims=True)
        levels = np.median(values[:, [0, -1], 0], axis=0)
        difference = levels[0] - levels[1]
        reference = float(self.a[0] - self.b[0])
        if abs(difference) < 0.02 or difference * reference <= 0:
            return np.full_like(values, np.nan)
        # Normalize common gain/offset from the two currently visible neutral
        # materials. A uniform illumination change must not look like motion.
        return (values - levels[1]) * (reference / difference) + self.b[0]

    def locate(self, rgb, *, visible_boundary=False):
        if rgb.shape != self.shape:
            return np.full(len(self.xy), np.nan)
        samples = _sample(rgb, self.xy)
        colors = self._features(samples)
        values = (colors - self.b) @ self.vector / self.contrast
        result = np.full(len(self.xy), np.nan)
        for i, line in enumerate(values):
            # Both interior endpoints must still expose the declared materials.
            if not visible_boundary:
                if (
                    np.max(
                        np.linalg.norm(colors[i, [0, -1]] - [self.a, self.b], axis=-1)
                    )
                    > self.feature_tolerance
                ):
                    continue
                brightness = samples[i, [0, -1]].sum(axis=-1) / self.end_rgb.sum(
                    axis=-1
                )
                if np.any(brightness < 0.4) or np.any(brightness > 2.5):
                    continue
            crossings = np.flatnonzero((line[:-1] > 0.5) & (line[1:] <= 0.5))
            edges = []
            for j in crossings:
                # An occluded interior point need not hide the boundary. Check
                # the actual materials on both sides of the crossing, including
                # brightness, so a black finger is not mistaken for support.
                valid = []
                for section, color, brightness in (
                    (slice(max(0, j - 1), j + 1), self.a, self.end_rgb[0].sum()),
                    (
                        slice(j + 1, min(len(line), j + 3)),
                        self.b,
                        self.end_rgb[1].sum(),
                    ),
                ):
                    ratios = samples[i, section].sum(axis=-1) / brightness
                    valid.append(
                        np.any(
                            (
                                np.linalg.norm(colors[i, section] - color, axis=-1)
                                < self.feature_tolerance
                            )
                            & (ratios >= 0.4)
                            & (ratios <= 2.5)
                        )
                    )
                if not all(valid):
                    continue
                edge = self.distances[j] + (
                    self.distances[j + 1] - self.distances[j]
                ) * (line[j] - 0.5) / (line[j] - line[j + 1])
                if visible_boundary and (
                    not np.isfinite(self.reference[i])
                    or abs(edge - self.reference[i]) > self.length / 2
                ):
                    continue
                edges.append(edge)
            if len(edges) == 1:
                result[i] = edges[0]
        return result

    def measure(self, rgb):
        if rgb.shape != self.shape:
            return None
        difference = self.locate(rgb) - self.reference
        difference = difference[np.isfinite(difference)]
        if len(difference) < 3:
            difference = self.locate(rgb, visible_boundary=True) - self.reference
            difference = difference[np.isfinite(difference)]
        if len(difference) < 3:
            return None
        median = float(np.median(difference))
        # A single partially covered scan must not dominate the visible
        # consensus. MAD estimates its spread; the raster precision floor
        # remains independent of object size, task and actuation thresholds.
        uncertainty = 0.2 + 1.4826 * float(np.median(abs(difference - median)))
        if uncertainty > 0.75:
            return None
        return [round(median, 3), round(uncertainty, 3)]
