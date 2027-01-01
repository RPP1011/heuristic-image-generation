"""Geometry checks for support surfaces and neighboring bowls."""

import unittest

import cv2 as cv
import numpy as np

from . import table_shape


def _settings(
    dishes=((45, 60, 26, 19), (107, 61, 26, 19)),
    edge=34,
    seed=0,
    textured=True,
    support=85,
):
    """Paint elliptical rims in front of a movable tabletop edge."""
    gray = np.full((120, 160), support, "u1")
    gray[:edge] = 170
    rng = np.random.default_rng(seed)
    for x, y, a, b in dishes:
        cv.ellipse(gray, (x, y), (a, b), 0, 0, 360, 226, -1)
        core = np.zeros_like(gray)
        cv.ellipse(core, (x, y), (a - 4, b - 4), 0, 0, 360, 1, -1)
        gray[core > 0] = rng.integers(12, 198, int(core.sum())) if textured else 129
    return gray


class TableShapeTest(unittest.TestCase):
    def test_detected_edge_limits_surface(self):
        for edge in (18, 34):
            gray = _settings(edge=edge)
            [(_, [(label, poly)])] = list(table_shape.propose(gray))
            self.assertEqual(label, "dining_table")
            self.assertLessEqual(len(poly), 12)
            self.assertAlmostEqual(poly[:, 1].min(), edge, delta=2)
            for center in ((45, 60), (107, 61)):
                self.assertGreater(cv.pointPolygonTest(poly, center, True), 0)

    def test_neighbor_confirms_second_bowl_without_double_counting(self):
        for seed in (0, 2):
            gray = _settings(seed=seed)
            pair = list(table_shape.companion(gray, []))
            self.assertEqual(len(pair), 2)
            first = pair[0][1][0][1]
            [(_, parts)] = list(table_shape.companion(gray, [first]))
            self.assertEqual(
                [p[0] for p in parts], ["bowl", "bowl_rim", "bowl_interior"]
            )
            self.assertGreater(abs(first[:, 0].mean() - parts[0][1][:, 0].mean()), 45)
            self.assertFalse(list(table_shape.companion(gray, [first, parts[0][1]])))

    def test_rings_and_flat_scenes_are_insufficient(self):
        for gray in (
            _settings(textured=False),
            _settings(dishes=()),
            _settings(dishes=((49, 64, 25, 18),), edge=28),
        ):
            self.assertFalse(list(table_shape.propose(gray)))
            self.assertFalse(list(table_shape.companion(gray, [])))

    def test_single_setting_requires_exposed_support(self):
        dishes = ((73, 63, 27, 18),)
        ramp = 50 + np.arange(160) // 2
        noise = np.random.default_rng(0).integers(20, 140, (120, 160))
        for support, expected in ((85, False), (ramp, True), (noise, False)):
            gray = _settings(dishes=dishes, edge=26, support=support)
            self.assertEqual(bool(list(table_shape.propose(gray))), expected)
            self.assertFalse(list(table_shape.companion(gray, [])))

    def test_vertical_repetition_cannot_confirm_neighbor(self):
        gray = _settings(dishes=((78, 34, 27, 18), (78, 84, 27, 18)), edge=6)
        self.assertFalse(list(table_shape.companion(gray, [])))

    def test_different_foreshortening_cannot_confirm_neighbor(self):
        gray = _settings(dishes=((44, 61, 25, 13), (107, 61, 25, 26)))
        self.assertFalse(list(table_shape.companion(gray, [])))
