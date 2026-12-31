"""Synthetic production and causal input checks."""

import json
import unittest

import numpy as np

from planning.grammar import explain, fit, vote


class GrammarTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(33)
        a = rng.integers(0, 2, (48, 4, 4), dtype=np.uint8)
        y, x = np.indices((8, 8))
        b = (4 * a[:, y // 2, x // 2] + 2 * (y % 2) + x % 2).astype(np.uint8)
        y, x = np.indices((16, 16))
        c = (b[:, y // 2, x // 2] + 12).astype(np.uint8)
        self.train = {4: a, 8: b, 16: c}
        self.centers = {
            n: np.repeat(np.arange(128, dtype=np.float32)[:, None], 12, axis=1)
            for n in (8, 16)
        }
        self.w = fit(self.train, self.centers)
        self.known = {k: v.astype(np.int16) for k, v in self.train.items()}
        self.y = np.arange(len(a)) % 8
        self.x = np.arange(len(a)) // 8

    def test_winner_and_explanation(self):
        self.assertLess(sum(x.nbytes for x in self.w.values()), 500000)
        for n in (8, 16):
            correction, keys = vote(self.w, n, self.known, self.y, self.x)
            p = np.exp(correction) * self.w[str(n) + "_prior"]
            expected = self.train[n][np.arange(len(keys)), self.y, self.x]
            np.testing.assert_array_equal(p.argmax(axis=1), expected)
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
            trace = explain(self.w, n, keys[0], expected[0])
            json.dumps(trace, allow_nan=False)
            self.assertEqual(trace["count"], trace["support"])
            self.assertAlmostEqual(trace["p"], float(p[0, expected[0]]), places=5)
            self.assertEqual("grandparent_band" in trace, n == 16)

    def test_targets_never_read(self):
        before, _ = vote(self.w, 8, self.known, self.y, self.x)
        self.known[8].fill(-1)
        self.known[16].fill(-1)
        after, _ = vote(self.w, 8, self.known, self.y, self.x)
        np.testing.assert_array_equal(before, after)
        abstain, keys = vote(self.w, 16, self.known, self.y, self.x)
        np.testing.assert_array_equal(abstain, 0)
        np.testing.assert_array_equal(keys, -1)

    def test_parent_only_fallback(self):
        self.known[4].fill(-1)
        correction, keys = vote(self.w, 16, self.known, self.y, self.x)
        self.assertTrue(np.isfinite(correction).all())
        self.assertTrue(((keys >= 0) & (keys < 512)).all())

    def test_wide_counts(self):
        train = {n: np.zeros((1025, n, n), dtype=np.uint8) for n in (4, 8, 16)}
        w = fit(train, self.centers)
        self.assertEqual(explain(w, 16, 0, 0)["count"], 1025 * 64)
