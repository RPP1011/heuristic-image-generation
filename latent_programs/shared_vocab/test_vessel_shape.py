"""Structural controls for the side view of a vessel."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import vessel_shape as vs


class VesselTests(unittest.TestCase):
    def test_only_an_enclosed_family_precedes_the_canopy_in_depth(self):
        from .shape_search import insert_families

        size = np.array([100, 100])
        box = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        body = box * 0.3 + 0.3
        rim = body * [1, 0.2] + [0, 0.24]
        bowls = [(1, [("bowl", body), ("bowl_rim", rim)], "test", {})]

        def order(role, end, visible=True):
            rows = [({"role": role}, box * end, "earlier")]
            result = insert_families(rows, size, bowls, visible_rim=visible)
            return [(p["role"], p.get("parent")) for p, _, _ in result]

        self.assertEqual(
            order("canopy", 80), [("canopy", None), ("bowl", None), ("bowl_rim", 1)]
        )
        for original in (
            order("canopy", 50),
            order("canopy", 80, False),
            order("person", 80),
        ):
            self.assertEqual(original[:2], [("bowl", None), ("bowl_rim", 0)])

    def test_flat_background(self):
        g = np.full((82, 142), 128, np.uint8)
        self.assertEqual([], vs.detect(g, cv.cvtColor(g, cv.COLOR_GRAY2RGB)))
        self.assertEqual([], vs.detect(g))
        self.assertEqual([], vs.detect(g[:10]))

    def test_separate_base(self):
        # Keep the bright rim and remove the supporting wall.
        g = np.full((90, 152), 30, np.uint8)
        x, y, radius, ratio = 81, 38, 24, 0.25
        filled = g.copy()
        yy, xx = np.indices(g.shape)
        u = (xx - x) / radius
        arc = (
            0.85
            * radius
            * np.minimum(1, 1.14 * np.sqrt(np.maximum(0, 1 - (1.1 * u) ** 2)))
        )
        filled[(yy >= y) & (yy < y + arc)] = 110
        for a in (g, filled):
            cv.ellipse(a, (x, y), (radius, 6), 0, 0, 360, 195, -1)
        seed = (x, y, radius, ratio, 1)
        with patch.object(vs, "seeds", return_value=[seed]):
            unsupported = vs.measure(g)[0]
            supported = vs.measure(filled)[0]
        self.assertLess(unsupported[15], 0.5)
        self.assertGreater(supported[15], 0.85)
        self.assertAlmostEqual(supported[12], 0.85, delta=0.10)
        self.assertFalse(vs.detect(g, cv.cvtColor(g, cv.COLOR_GRAY2RGB)))

    def test_color_changes_do_not_replace_rim(self):
        # Every candidate needs a foreground lip and a complete lower edge.
        evidence = np.array(
            [
                [
                    48,
                    39,
                    11,
                    0.48,
                    0.8,
                    45,
                    0.8,
                    67,
                    42,
                    150,
                    82,
                    60,
                    0.96,
                    28,
                    31,
                    0.98,
                    7,
                    8,
                    3,
                    3,
                    6,
                    46,
                    21,
                    35,
                    12,
                    49,
                    66,
                    32,
                    42,
                    72,
                    7,
                ]
            ]
        )
        self.assertTrue(vs.qualify(evidence)[0])
        for j in (5, 6, 13, 15):
            incomplete = evidence.copy()
            incomplete[0, j] = 0
            self.assertFalse(vs.qualify(incomplete)[0])
