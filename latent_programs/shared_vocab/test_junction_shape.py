"""Tests for compact housings attached to a thin support."""

import unittest

import numpy as np

from .junction_shape import ARM, WIRE, detect


def junction(top=False, second=True):
    g = np.full((112, 160), 204, "u1")
    y = 33 if top else 38
    g[y, 43:114] = 121
    g[33:45, 40:45] = 48
    if second:
        g[33:45, 111:116] = 48
    return g


class JunctionTests(unittest.TestCase):
    def test_two_housings(self):
        for top in (False, True):
            for shift in (-11, 0, 13):
                g = np.roll(junction(top), shift, axis=1)
                found = detect(g)
                self.assertEqual(len(found), 2)
                centers = []
                for score, parts, rule, detail in found:
                    self.assertGreater(score, 0)
                    self.assertEqual(rule, WIRE if top else ARM)
                    ((role, q),) = parts
                    self.assertEqual(role, "traffic_light")
                    self.assertEqual(q.shape, (4, 2))
                    center = q.mean(axis=0) * g.shape[::-1]
                    centers.append(center[0])
                    self.assertAlmostEqual(center[1], 39, delta=0.6)
                    self.assertLess(
                        abs(detail["arm_height"] - (0.05 if top else 0.5)), 0.11
                    )
                np.testing.assert_allclose(
                    sorted(centers), np.array([42.5, 113.5]) + shift, atol=0.6
                )

    def test_single_housing_requires_side_arm(self):
        self.assertFalse(detect(junction(True, False)))
        self.assertEqual(len(detect(junction(False, False))), 1)

    def test_breaking_wire_or_detaching_housings_prevents_claim(self):
        g = junction(True)
        g[:, 67:92] = 204
        self.assertFalse(detect(g))
        g = junction(False)
        g[:, 45:48] = 204
        g[:, 108:111] = 204
        self.assertFalse(detect(g))
        g = junction()
        g[g == 121] = 204
        self.assertFalse(detect(g))

    def test_thick_bar(self):
        g = junction(False)
        g[34:42, 45:111] = 48
        self.assertFalse(detect(g))
