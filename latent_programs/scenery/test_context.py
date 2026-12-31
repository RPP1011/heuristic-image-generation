import unittest

import numpy as np

from scenery.discover import histogram
from scenery.explain import evidence
from scenery.model import SceneModel
from scenery.report import score
from scenery.shared import INDEX, conditional, surroundings


class ContextTests(unittest.TestCase):
    def test_evidence_reconstructs_distance_gap(self):
        rng = np.random.default_rng(12)
        ids = np.zeros((1, 64), dtype=int)
        ids[0, 32:] = 1
        centers = rng.uniform(size=(24, 240))
        r = evidence(ids, centers)
        x = np.hstack((histogram(ids), histogram(ids, spatial=True)))
        d = np.sort(((centers - x) ** 2).sum(1))
        self.assertAlmostEqual(sum(r["contributions"]) + r["bias"], d[1] - d[0])
        self.assertEqual(r["contributions"][0], r["contributions"][1])

    def test_quadrants_preserve_total(self):
        grid = np.zeros((2, 8, 8), int)
        grid[0, :4, 4:] = 1
        grid[1, 4:, :4] = 1
        bag = histogram(grid, k=2)
        regions = histogram(grid, k=2, spatial=True).reshape(2, 4, 2)
        np.testing.assert_equal(bag[0], bag[1])
        np.testing.assert_allclose((regions**2).sum(1), bag**2)
        np.testing.assert_equal(regions[:, :, 1], [[0, 0.5, 0, 0], [0, 0, 0.5, 0]])

    def test_tile_excluded_in_both_summaries(self):
        from unittest.mock import patch

        ids = np.zeros((2, 64), int)
        ids[1, INDEX] = 17
        with patch("scenery.shared.nearest", side_effect=lambda x, c: x):
            x = surroundings(ids, None)
        self.assertEqual(x.shape, (2, 240))
        np.testing.assert_equal(x[0], x[1])
        self.assertEqual(ids[1, INDEX], 17)
        np.testing.assert_allclose((x[:, :48] ** 2).sum(1), 1, atol=1e-6)
        np.testing.assert_allclose((x[:, 48:] ** 2).sum(1), 1, atol=1e-6)

    def test_validation_labels_do_not_fit_predictors(self):
        x = np.arange(4)
        train = x < 2

        def fit(y):
            return conditional(x, x, np.array(y), train, 2)

        a = fit([0, 1, 1, 1])
        b = fit([0, 1, 0, 0])
        for r, s in zip(a, b):
            np.testing.assert_equal(r, s)
        np.testing.assert_allclose(a[-1].sum(-1), 1)
        np.testing.assert_allclose(a[-1][0, 1], (a[1][0] + a[2][1]) / 2)

    def test_scene_is_an_independent_edit(self):
        m = object.__new__(SceneModel)
        m.plates = {"51": {"context": 1, "box": [0.2, 0.3, 0.2, 0.4]}}
        m.terms = {"snow": [-1, 2]}
        self.assertIsNone(m.context("unknown"))
        self.assertEqual(m.context("Snow snow")["score"], 2)
        layer = {"size": [0.1, 0.2], "center": [0.5, 0.5], "annotation": 42}
        p = {"layers": [layer]}
        q = m.switch(p, 1, relocate=False)
        self.assertEqual(q["layers"], p["layers"])
        moved = m.switch(p, 1)
        self.assertEqual(moved["layers"][0]["annotation"], 42)
        self.assertNotEqual(moved["layers"], q["layers"])
        self.assertNotIn("scene", p)
        self.assertRaises(ValueError, m.switch, p, 2)

    def test_center_and_extra(self):
        row = {
            "target": "cat",
            "box": [1, 1, 6, 6],
            "detections": [["cat", 0.9, [5, 5, 10, 10]], ["dog", 0.7, [2, 2, 4, 4]]],
        }
        self.assertEqual(score(row), (False, True))
        row["detections"][0][-1] = [0, 0, 4, 4]
        self.assertEqual(score(row), (True, True))
