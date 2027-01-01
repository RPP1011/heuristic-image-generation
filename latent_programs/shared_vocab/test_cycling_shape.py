"""Check wheel and frame evidence independently of a raised rack."""

import unittest

import cv2 as cv
import numpy as np

from . import cycling_shape as cs


def mount(frame=True, rack=True):
    g = np.full((106, 160), 190, "u1")
    for x in (35, 108):
        cv.circle(g, (x, 89), 16, 28, 2, cv.LINE_AA)
        cv.circle(g, (x, 89), 2, 26, -1)
    if frame:
        for a, b in [
            ((35, 89), (44, 65)),
            ((108, 89), (99, 65)),
            ((44, 65), (98, 65)),
            ((45, 65), (74, 89)),
            ((74, 89), (98, 65)),
        ]:
            cv.line(g, a, b, 42, 1, cv.LINE_AA)
    if rack:
        cv.rectangle(g, (76, 17), (131, 68), 30, 1, cv.LINE_AA)
    return g


class TestCycling(unittest.TestCase):
    def test_length_and_flips(self):
        for mirrored in (False, True):
            g = mount()
            if mirrored:
                g = g[:, ::-1]
            [(score, group, _, details)] = cs.detect(g)
            self.assertGreater(score, 0.5)
            self.assertEqual(
                [k for k, q in group], ["bicycle", "cargo_rack", "wheel", "wheel"]
            )
            self.assertTrue(details["paired_rails"])
            for role, q in group:
                self.assertLessEqual(len(q), 12)
                self.assertTrue(np.all((q >= 0) & (q <= 1)))
            observed = np.array([q.mean(0)[0] * 160 for k, q in group if k == "wheel"])
            expected = [51.5, 124.5] if mirrored else [35.5, 108.5]
            np.testing.assert_allclose(observed, expected, atol=2)

    def test_optional_rack(self):
        [(_score, parts, _, info)] = cs.detect(mount(rack=False))
        self.assertFalse(info["paired_rails"])
        self.assertEqual([k for k, q in parts], ["bicycle", "wheel", "wheel"])

    def test_pair_alone(self):
        self.assertFalse(cs.detect(mount(False, False)))
        g = mount()
        g[:, :68] = 190
        self.assertFalse(cs.detect(g))
        self.assertFalse(cs.detect(np.full_like(g, 128)))
