"""Check tapered silhouettes without source photographs."""

import unittest

import numpy as np

from .root_shape import propose


def fan(number, shift=0):
    y, x = np.indices((104, 160))
    x = x - 80 - shift
    y = y - 15
    radius = np.hypot(x, y)
    angle = np.arctan2(x, y)
    g = np.full(x.shape, 55.0)
    for phase in np.linspace(-1, 1, number):
        distance = abs(angle - phase) / 0.095
        inside = (distance <= 1) & (radius > 19) & (radius < 64)
        g[inside] = 180 - 125 * distance[inside] ** 1.4
    return g.astype("u1")


class RootTest(unittest.TestCase):
    def test_separate_proposals(self):
        for shift in [-8, 0, 8]:
            out = list(propose(fan(10, shift)))
            self.assertGreaterEqual(len(out), 5)
            for score, family in out:
                self.assertEqual(len(family), 1)
                label, q = family[0]
                self.assertEqual(label, "carrot")
                self.assertTrue(np.all(q >= 0))
                self.assertTrue(np.all(q <= (160, 104)))

    def test_parallel_ridges_and_flat_sectors_are_rejected(self):
        stripes = np.tile(
            np.array([55, 70, 110, 152, 183, 152, 110, 70], "u1"), (104, 20)
        )
        sectors = np.where(fan(10) > 65, 180, 55).astype("u1")
        for image in (stripes, sectors):
            self.assertEqual(list(propose(image)), [])

    def test_removed_spoke_stays_absent(self):
        image = fan(10)
        y, x = np.indices(image.shape)
        absent = abs(np.arctan2(x - 80, y - 15) - 1 / 9) < 0.1
        image[absent] = 55
        output = list(propose(image))
        self.assertTrue(output)
        for _, family in output:
            cx, cy = np.rint(family[0][1].mean(0)).astype(int)
            self.assertFalse(absent[cy, cx])

    def test_insufficient_evidence(self):
        for g in [fan(2), np.full((120, 160), 127, "u1")]:
            self.assertEqual(list(propose(g)), [])
