"""Geometry and negative controls for the upper-wall search."""

import unittest

import cv2 as cv
import numpy as np

from .corner_shape import propose


def _scene(seams=(44, 106), depth=51):
    y, x = np.indices((120, 160))
    gray = np.full(x.shape, 185, dtype="u1")
    for i, seam in enumerate(seams):
        gray[x >= seam + (-1) ** i * y * 0.06] -= 35
    # A foreground with a straight upper edge interrupts all the seams.
    gray[depth:] = np.where((x[depth:] // 8 + y[depth:] // 7) % 2, 52, 80)
    return gray


class CornerTest(unittest.TestCase):
    def test_independent_walls_share_seams(self):
        frame = _scene()
        for gray, seams in [
            (frame, [44, 106]),
            (255 - frame, [44, 106]),
            (cv.flip(frame, 1), [54, 116]),
            (cv.GaussianBlur(frame, (3, 3), 0.65), [44, 106]),
        ]:
            walls = []
            for score, parts in propose(gray):
                self.assertTrue(0 < score <= 1)
                self.assertEqual(len(parts), 1)
                role, q = parts[0]
                self.assertEqual(role, "wall")
                self.assertTrue(3 <= len(q) <= 12)
                self.assertTrue(np.all((q >= 0) & (q <= gray.shape[::-1])))
                self.assertGreater(cv.contourArea(q.astype("f")), 1200)
                walls.append(q)
            self.assertEqual(len(walls), 3)
            for i, x in enumerate(seams):
                self.assertAlmostEqual(walls[i][1, 0], x, delta=2)
                self.assertAlmostEqual(walls[i][2, 1], 51, delta=2)
                np.testing.assert_allclose(walls[i][[1, 2]], walls[i + 1][[0, -1]])

    def test_moving_the_seam_changes_both_boundaries(self):
        for x in [51, 96]:
            walls = propose(_scene((x,), depth=62))
            left, right = [parts[0][1] for _, parts in walls]
            self.assertAlmostEqual(left[1, 0], x, delta=2)
            self.assertAlmostEqual(right[0, 0], x, delta=2)

    def test_requires_exposed_fields_and_occlusion(self):
        pole = _scene(())
        pole[:51, 68:72] = 95
        smooth = _scene()
        smooth[51:] = 52
        for frame in (
            _scene(seams=()),
            _scene(depth=120),
            _scene((18,)),
            _scene(range(20, 141, 20)),
            pole,
            smooth,
            np.zeros((24, 160), dtype="u1"),
        ):
            self.assertEqual(list(propose(frame)), [])
