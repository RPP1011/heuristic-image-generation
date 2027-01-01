"""Controlled panels and seam interventions."""

import unittest

import cv2 as cv
import numpy as np

from . import canopy_ribs_shape as ribs


def sample(taper=0.22, color=(239, 106, 45), slope=0.12, width=64):
    rgb = np.full((108, 160, 3), 50, "u1")
    y, x = np.mgrid[:108, :160]
    u = (x - 30) / width
    dy = 42 + (x - 30) * slope - y
    roof = np.maximum(0, 1 - 4 * (u - 0.5) ** 2) ** 0.73 * 0.215 * width
    active = (dy >= 0) & (dy < roof)
    rgb[active] = color
    panel = abs(u - 0.5) < 0.22 - 0.5 * taper * dy / (width * 0.215)
    rgb[panel & active] = [224, 221, 219]
    rgb = cv.GaussianBlur(rgb, (3, 3), 0.58)
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), rgb


class CanopyRibTests(unittest.TestCase):
    def test_same_shape_across_chromatic_axes(self):
        for color in [(239, 106, 45), (50, 119, 239), (209, 58, 108)]:
            with self.subTest(color=color):
                found = ribs.detect(*sample(color=color))
                self.assertEqual(len(found), 1)
                _, parts, _, details = found[0]
                self.assertEqual(
                    [name for name, _ in parts], ["umbrella", "umbrella_panel"]
                )
                self.assertGreater(details["seam_taper"], 0.06)
                body, panel = [q for _, q in parts]
                self.assertTrue(((body >= 0) & (body <= 1)).all())
                self.assertLess(np.ptp(panel[:5, 0]), np.ptp(panel[-2:, 0]))
                for pt in panel:
                    d = cv.pointPolygonTest(body.astype("f"), tuple(pt), True)
                    self.assertGreaterEqual(d, -1.0e-6)

    def test_reject_parallel_and_diverging_seams_with_fixed_geometry(self):
        gray, rgb = sample()
        yuv, candidates = ribs._pairs(rgb)
        q = next(q for q in candidates if ribs._seams(yuv, q) is not None)
        for taper in [0, -0.18]:
            _, altered = sample(taper)
            self.assertIsNone(ribs._seams(cv.cvtColor(altered, cv.COLOR_RGB2YCrCb), q))
            self.assertFalse(ribs.detect(gray, altered))

    def test_missing_flank(self):
        gray, rgb = sample()
        rgb[:, :53] = 50
        self.assertFalse(ribs.detect(gray, rgb))
        self.assertFalse(ribs.detect(gray))
