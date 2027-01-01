"""Controls for the surrounding-edge check and partial pose fit."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import outline_shape
from .profile_shape import candidates, tables


class OutlineTest(unittest.TestCase):
    def test_inventory_and_full_frame_measure_the_same_edges(self):
        from .room_rules import search_frame

        rng = np.random.default_rng(381)
        for h, w in [(425, 640), (640, 425), (160, 120), (320, 320)]:
            rgb = rng.integers(0, 256, (h, w, 3), "u1")
            f = 160 / max(h, w)
            reduced = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            np.testing.assert_array_equal(search_frame(rgb), search_frame(reduced))

    def test_constant_frame_and_repeated_edges(self):
        a, b = tables()
        for period in [0, 8, 16, 32]:
            g = np.full((120, 160), 126, "u1")
            if period:
                g[:, np.arange(160) % period < period / 2] = 222
            peaks = candidates(g, b + 0.35 * a, minimum=3.45, limit=None)
            self.assertFalse(list(outline_shape.propose(g, peaks)))
            self.assertTrue(np.isfinite(outline_shape.describe(g, 55, 42, 16)).all())

    def test_threshold_direction_and_clipping(self):
        data = (
            np.zeros(2),
            np.ones(2),
            np.array([0.5, -1.0]),
            np.array([1, 0]),
            np.array([2.0, 3.0]),
            np.array([0.3, 0.8]),
        )
        with patch.object(outline_shape, "parameters", return_value=data):
            linear, checks = outline_shape.evaluate(np.array([[3, 2], [10, 1], [5, 4]]))
        np.testing.assert_allclose(linear, [-0.5, 1, -2])
        np.testing.assert_allclose(checks, [-1.1, 0.5, 1.1])

    def test_cropped_body_keeps_measured_head(self):
        g = np.zeros((100, 160), "u1")
        head = np.array([[73, 25], [82, 25], [78, 37]], float)
        body = np.array([[66, 36], [90, 36], [82, 70]], float)
        wide = np.array([[61, 36], [93, 36], [86, 100]], float)
        fit = [("person", body), ("person_head", head)]
        pose = [0.0] * 23
        pose[2:5] = [78, 31, 18]
        pose[-1] = (len(g) - 31) / 18
        with (
            patch.object(
                outline_shape, "measure", return_value=(0.95, 0.92, pose, fit)
            ),
            patch.object(
                outline_shape,
                "fit_body",
                return_value=([("person", wide), ("person_head", head * 1.18)],),
            ),
        ):
            ((_, rows, trace),) = outline_shape.propose(g, [()])
            np.testing.assert_allclose(rows[0][1] * g.shape[::-1], wide)
            np.testing.assert_allclose(rows[1][1] * g.shape[::-1], head)
            self.assertEqual(trace["torso_scale"], 1.18)
            pose[-1] = 7
            self.assertFalse(list(outline_shape.propose(g, [()])))

    def test_context_reads_both_sides(self):
        g = np.zeros((161, 161), "u1")
        cv2.circle(g, (80, 48), 10, 220, -1)
        cv2.rectangle(g, (56, 60), (104, 110), 170, -1)
        before = outline_shape.describe(g, 80, 48, 18)
        for x in (35, 125):
            changed = g.copy()
            cv2.rectangle(changed, (x - 8, 40), (x + 8, 105), 170, -1)
            self.assertGreater(
                np.linalg.norm(outline_shape.describe(changed, 80, 48, 18) - before), 1
            )
