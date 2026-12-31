"""Synthetic word/split correlations only."""

import io
import json
import unittest

import numpy as np

from planning.intent import explain, fit, plan, vote


def example():
    # Both terms occur with the same overall energy distribution. They differ
    # in where the energetic band occurs and its preferred signed direction.
    texts = ["dasher dasher"] * 40 + ["looper"] * 40
    grids = {}
    centers = {}
    for n in (4, 8, 16):
        grids[n] = np.zeros((len(texts), n, n), np.uint8)
        grids[n][:40, : n // 2, :] = 1
        grids[n][40:, n // 2 :, :] = 2
        centers[n] = np.zeros((128, 12), np.float32)
        centers[n][1, :6] = 2
        centers[n][1, 6:] = -2
        centers[n][2] = -centers[n][1]
    return grids, centers, texts


class IntentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = fit(*example())

    def test_placement_and_split(self):
        w = self.weights
        prepared = plan(w, ["dasher", "looper"])
        for n in (4, 8, 16):
            first = vote(w, n, prepared, np.array([0, 0]), np.array([0, 0]))
            last = vote(w, n, prepared, np.array([n - 1, n - 1]), np.array([1, 1]))
            self.assertEqual(first.shape, (2, 128))
            self.assertEqual(first.dtype, np.float32)
            self.assertGreater(first[0, 1], first[0, 2])
            self.assertGreater(first[0, 1], last[0, 1])
            self.assertLess(first[1, 2], last[1, 2])
            self.assertGreater(last[1, 2], last[1, 1])

    def test_exact_term_accounting(self):
        w = self.weights
        text = "DASHER, looper"
        detail = explain(w, 16, text, 6, 9, 1)
        json.dumps(detail, allow_nan=False)
        self.assertEqual(len(detail["terms"]), 2)
        self.assertEqual(detail["terms"][0]["support"], 40)
        self.assertAlmostEqual(
            detail["log_ratio"],
            float(vote(w, 16, plan(w, [text]), [6], [9])[0, 1]),
            places=6,
        )

    def test_unknown_empty_and_repeated(self):
        w = self.weights
        p = plan(w, ["", "zzz", "dasher", "dasher dasher dasher"])
        scores = vote(w, 8, p, [1] * 4, [3] * 4)
        np.testing.assert_array_equal(scores[:2], 0)
        np.testing.assert_array_equal(scores[2], scores[3])
        arrays = io.BytesIO()
        np.savez_compressed(arrays, **w)
        arrays.seek(0)
        with np.load(arrays, allow_pickle=False) as loaded:
            self.assertEqual(explain(loaded, 4, "zzz", 1, 2, 3)["terms"], [])

    def test_no_predictive_vocabulary(self):
        g, c, texts = example()
        w = fit(g, c, ["common"] * len(texts))
        prepared = plan(w, ["common"])
        np.testing.assert_array_equal(vote(w, 4, prepared, [0], [0]), 0)
