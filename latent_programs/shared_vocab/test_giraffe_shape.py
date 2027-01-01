"""Check independent evidence for the patches, head and muzzle."""

import unittest

import cv2 as cv
import numpy as np

from .giraffe_shape import propose


def profile(seed, spots=True, face=True):
    rng = np.random.default_rng(seed)
    g = np.full((120, 160), 95, "u1")
    cv.fillConvexPoly(g, np.array([(4, 120), (54, 120), (93, 33), (74, 23)]), 224)
    if spots:
        for j, y in enumerate(range(37, 121, 11)):
            x0 = 80 - (y - 27) * 0.57
            for x in [-9, 3] if j % 2 == 0 else [-3, 9]:
                center = (round(x0 + x + rng.uniform(-1, 1)), y + rng.integers(-1, 2))
                cv.ellipse(
                    g,
                    center,
                    (rng.integers(3, 6), rng.integers(4, 6)),
                    rng.integers(-70, 70),
                    0,
                    360,
                    int(rng.integers(20, 65)),
                    -1,
                )
    if face:
        cv.fillConvexPoly(
            g,
            np.array([[70, 32], [69, 17], [94, 16], [128, 28], [126, 39], [103, 41]]),
            231,
        )
        cv.ellipse(g, (84, 26), (5, 4), 0, 0, 360, 0, -1)
        cv.circle(g, (120, 32), 4, 0, -1)
    return cv.GaussianBlur(g, (3, 3), 0.55)


class GiraffeTest(unittest.TestCase):
    def test_hierarchy_and_geometry(self):
        for seed in (28, 45, 65):
            for flip in (False, True):
                g = profile(seed)
                if flip:
                    g = cv.flip(g, 1)
                ((_, parts),) = propose(g)
                self.assertEqual(
                    [p[0] for p in parts], ["giraffe", "giraffe_neck", "giraffe_head"]
                )
                self.assertEqual(parts[-1][2], 1)
                for _, q, *_ in parts:
                    self.assertTrue(3 <= len(q) <= 12)
                    self.assertTrue(np.all((q >= 0) & (q <= g.shape[::-1])))
                trunk, neck, head = (part[1] for part in parts)
                self.assertLess(head[:, 1].mean(), neck[:, 1].mean())
                self.assertLess(neck[:, 1].mean(), trunk[:, 1].mean())
                self.assertAlmostEqual(head[:, 0].mean(), 62 if flip else 98, delta=9)
                self.assertEqual(cv.intersectConvexConvex(trunk, head)[0], 0)

    def test_unsupported_profiles(self):
        for seed in (28, 45, 65):
            for frame in (profile(seed, spots=False), profile(seed, face=False)):
                self.assertFalse(list(propose(frame)))

    def test_window_grid(self):
        g = np.full((120, 160), 218, "u1")
        for x in range(0, 160, 13):
            for y in range(0, 120, 13):
                cv.rectangle(g, (x, y), (x + 9, y + 9), 34, -1)
        self.assertFalse(list(propose(g)))
        self.assertFalse(list(propose(np.zeros_like(g))))
