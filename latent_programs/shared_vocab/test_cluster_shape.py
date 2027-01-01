"""Check the evidence and ownership boundaries for articulated and round contours."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import cluster_shape as shapes
from . import radial_shape as radial
from .coverage_study import foreground
from .measure_cluster import iou


class TestCluster(unittest.TestCase):
    def test_silhouette_preserves_bends(self):
        mask = np.zeros((132, 120), "u1")
        cv.circle(mask, (45, 22), 13, 1, -1)
        cv.line(mask, (45, 29), (57, 69), 1, 23)
        for a, b in [
            ((47, 41), (78, 47)),
            ((52, 69), (29, 113)),
            ((59, 69), (76, 110)),
        ]:
            cv.line(mask, a, b, 1, 10)
        path = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0][0]
        q, fit, fill = shapes.simplify(path)
        self.assertLessEqual(len(q), 12)
        self.assertGreater(fit, 0.78)
        self.assertLess(fill, 0.7)
        self.assertTrue(np.isfinite(shapes.border_context(mask, q)).all())
        self.assertGreater(iou(q, [["baseball", 24, 8, 85, 120]], False)[1], 0.8)

    def test_blank_region_even_with_high_votes(self):
        g = np.full((110, 160), 128, "u1")
        rgb = np.repeat(g[:, :, None], 3, axis=2)
        candidate = [([80, 55, 54, 0.82, 0.07], 8, 7)]
        self.assertIsNone(shapes.pizza(g, rgb, 5, candidate, None))
        self.assertEqual(shapes.decide(g, rgb, [], 5, []), [])
        self.assertEqual(shapes.detect(g, rgb), [])

    def test_projected_rim(self):
        g = np.zeros((118, 160), "u1")
        cv.ellipse(g, (79, 58), (49, 32), 0, 0, 360, 200, -1)
        params, features = radial.describe(g, radial.broad(g))
        self.assertTrue(np.isfinite(features).all())
        items = [["plate", 30, 26, 128, 90]]
        self.assertGreater(max(iou(q, items, True)[1] for q in params), 0.8)
        with patch.object(radial, "check", return_value=1):
            self.assertIsNone(shapes.pizza(g, None, 0, [(params[0], 7, 7)], None))
            _, q, _, _ = shapes.pizza(
                g, None, 2, [([78, 58, 94, 0.7, 0.1], 7, 7)], None
            )
            self.assertEqual(q.shape, (12, 2))
            self.assertTrue(((q >= 0) & (q <= 1)).all())

    def test_relative_chroma(self):
        rgb = np.random.default_rng(214).integers(0, 255, (104, 160, 3), "u1")
        q = (72, 46, 40, 0.71, 0.08)
        a = radial.structure(rgb, q)
        b = radial.structure(rgb[:, :, ::-1], q)
        np.testing.assert_allclose(a, b, atol=0.0001, rtol=0.0001)

    def test_protect_previous_foreground_and_allow_neighbors(self):
        size = np.array([160, 120])
        q = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.6], [0.1, 0.6]])
        ground = [[0, 0], [160, 0], [160, 120], [0, 120]]
        rows = [
            [{"role": "ground"}, ground, "support"],
            [{"role": "person"}, (q * size).tolist(), "known"],
        ]
        found = [("person", q + [x, 0], 6.0, 2.0) for x in (0, 0.34, 0.37)]
        revised = shapes.insert(rows, size, found, trace=True)
        self.assertEqual(len(revised), 3)
        self.assertEqual(revised[-1][0], {"role": "person", "form": "fabric"})
        self.assertTrue(revised[-1][2]["uncertain"])
        full = rows * 48
        self.assertIs(shapes.insert(full, size, found), full)
        result = foreground({"size": size.tolist(), "selected": rows}, found)
        self.assertEqual(len(result["selected"]), 3)
        self.assertIs(foreground(result, found), result)
        self.assertEqual(len(rows), 2)

    def test_fragments_require_independent_support(self):
        g = np.zeros((100, 150), "u1")
        q = np.array([[42, 50], [70, 50], [68, 90], [48, 90]])
        self.assertIsNone(shapes.extend(g, q, (2, 51, 28, 11, 0.58, 2)))
        with (
            patch.object(shapes, "evaluate", return_value=4),
            patch.object(shapes, "crown", return_value=(0,) * 6),
        ):
            self.assertIsNone(shapes.person(g, 6, 3, 0.91, 0.55, q, None))
