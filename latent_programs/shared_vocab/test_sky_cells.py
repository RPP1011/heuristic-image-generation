"""Separate cell evidence, the geometric fit and ownership of visible regions."""

import unittest

import cv2 as cv
import numpy as np

from . import sky_cells, sky_shape
from .audit_sky import mask, overlap, reference
from .object_shapes import layer


def coast(depth):
    y, x = np.mgrid[:120, :160]
    boundary = depth + np.round(1.7 * np.sin(x / 8))
    water = np.random.default_rng(4).integers(25, 164, y.shape) + np.sin(y * 1.6) * 25
    water = cv.blur(water, (3, 1))
    sky = 164 + y * 0.59 + 3 * np.sin(x / 24)
    return np.where(y < boundary, sky, water).astype("u1"), y < boundary


class SkyCellsTest(unittest.TestCase):
    def test_votes_and_corrected_geometry(self):
        for d in (35, 45, 55):
            g, truth = coast(d)
            for field in (g, g[:, ::-1]):
                signals = sky_cells.votes(sky_cells.features(field))
                corrected = np.where(np.arange(10)[:, None] < d / 12, 3, -3) * np.ones(
                    (10, 10)
                )
                for grid in (signals, corrected):
                    boundary = sky_cells.fit(field, grid)
                    self.assertIsNotNone(boundary)
                    actual = mask(field.shape, sky_shape.polygon(boundary))
                    target = truth if field is g else truth[:, ::-1]
                    self.assertGreater(overlap(actual, target), 0.88)
            self.assertIsNone(sky_cells.fit(g, np.zeros((10, 10))))

    def test_no_boundary_no_sky(self):
        gray = np.full((120, 160), 180, "u1")
        for field in (gray, gray + np.arange(120, dtype="u1")[:, None] // 3):
            self.assertIsNone(sky_cells.fit(field, np.ones((10, 10)) * 3))
            self.assertIsNone(sky_cells.estimate(field))

    def test_rough_horizon_below_grid_scale(self):
        for d in (5, 7, 9):
            g, truth = coast(d)
            self.assertFalse(list(sky_shape.propose(g)))
            [(score, parts, detail)] = sky_shape.search(g)
            self.assertGreater(score, 0.70)
            self.assertTrue(detail["sky_rule"].startswith("rough ridge"))
            self.assertGreater(overlap(truth, mask(g.shape, parts[0][1])), 0.65)
        # A flat stripe along the upper border supplies no uneven silhouette.
        g[0:10] = 180
        g[10:20] = 90
        self.assertIsNone(sky_cells.sliver(g))

    def test_repeated_room_estimate_and_parent_remap(self):
        def item(role, x, end, parent=None):
            a = {"role": role}
            if parent is not None:
                a["parent"] = parent
            return (a, np.array([[x, 0], [end, 0], [end, 18], [x, 18]]), "test")

        for scale in [1, 4]:
            rows = [
                item("person", 25, 44),
                item("person_head", 30, 38, 0),
                item("wall", 0, 39),
                item("wall", 2, 35),
                item("wall", 39, 83),
                item("sky", 0, 84),
            ]
            kept = layer([(a, q * scale, t) for a, q, t in rows])
            self.assertEqual(
                [a["role"] for a, _, _ in kept],
                ["sky", "wall", "wall", "person", "person_head"],
            )
            self.assertEqual(kept[-1][0]["parent"], 3)

    def test_strip_review(self):
        a = reference((100, 100), "0h1234567a")
        self.assertEqual(
            a.sum(0)[::10].tolist(), [0, 4, 10, 20, 30, 40, 50, 60, 70, 100]
        )
