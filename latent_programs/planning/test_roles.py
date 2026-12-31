"""Synthetic wavefront, trace and directional evidence tests."""

import json
import unittest

import numpy as np

from planning.roles import explain, fit, vote


class RoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The row pattern 0011 is unpredictable from one prior row but
        # determined by the second preceding one. Randomize starting phase.
        cls.centers = {}
        cls.train = {}
        for n in (8, 16):
            centers = np.zeros((128, 12), np.float32)
            centers[1] = [1, -1] * 6
            cls.centers[n] = centers
            rows = (np.arange(n) + np.arange(128)[:, None]) % 4
            cls.train[n] = np.repeat((rows >= 2)[..., None], n, axis=2).astype(np.uint8)
        cls.w = fit(cls.train, cls.centers)

    def test_capacity_and_counts(self):
        self.assertLess(sum(a.nbytes for a in self.w.values()), 700_000)
        for n in (8, 16):
            self.assertEqual(self.w[f"total_{n}"].sum(), 128 * n * n)
            near = self.w[f"near_{n}"]
            self.assertEqual(near[0].sum(), 128 * n * (n - 1))
            self.assertEqual(near[1, 0, 1], 0)
            self.assertEqual(near[0, 0, 1], 128 * n * (n - 1) // 4)
            pairs = self.w[f"pairs_{n}"]
            self.assertEqual(pairs[0].sum(), 128 * (n - 1) ** 2)
            self.assertEqual(pairs[1].sum(), 128 * n * (n - 2))
            self.assertEqual(pairs[2].sum(), 128 * n * (n - 2))

    def test_far_role_resolves_ambiguity(self):
        a = np.full((2, 8, 8), -1, np.int16)
        a[:, 1, 0] = 0
        a[:, 0, 0] = [0, 1]
        evidence, keys = vote(self.w, 8, {8: a}, [2, 2], [0, 0])
        self.assertGreater(evidence[0, 1], evidence[0, 0])
        self.assertGreater(evidence[1, 0], evidence[1, 1])
        self.assertNotEqual(keys[0], keys[1])
        report = explain(self.w, 8, keys[0], 1)
        self.assertEqual(report["rule"], "north+far_north")
        self.assertEqual(report["hits"], report["support"])
        self.assertAlmostEqual(report["log_ratio"], evidence[0, 1], places=6)
        json.dumps(report, allow_nan=False)

    def test_wavefront_and_probabilities(self):
        rng = np.random.default_rng(712)
        for n in (8, 16):
            a = rng.integers(2, size=(32, n, n), dtype=np.int16)
            y, x = rng.integers(n, size=(2, 32))
            original = a.copy()
            first, keys = vote(self.w, n, {n: a}, y, x)
            np.testing.assert_array_equal(original, a)
            self.assertTrue(np.isfinite(first).all())
            counts = self.w[f"total_{n}"].astype(float) + 1
            np.testing.assert_allclose(
                np.exp(first) @ (counts / counts.sum()), 1, rtol=1e-6
            )
            for i, (r, c) in enumerate(zip(y, x, strict=True)):
                a[i][np.indices((n, n)).sum(0) >= r + c] = 127
                info = explain(self.w, n, keys[i], 0)
                self.assertAlmostEqual(first[i, 0], info["log_ratio"], places=5)
            second, keys2 = vote(self.w, n, {n: a}, y, x)
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(keys, keys2)

    def test_abstention(self):
        a = np.full((3, 8, 8), -1, np.int16)
        a[0] = 0
        a[1, 0, 0] = 127  # never observed
        evidence, keys = vote(self.w, 8, {8: a}, [0, 0, 4], [0, 1, 3])
        np.testing.assert_array_equal(keys, [-1, -1, -1])
        self.assertFalse(evidence.any())
        self.assertEqual(explain(self.w, 8, -1, 0)["support"], 0)

    def test_no_horizontal_wrap(self):
        a = np.full((1, 8, 8), -1, np.int16)
        a[0, 0, -1] = 1
        _, keys = vote(self.w, 8, {8: a}, [1], [0])
        self.assertEqual(keys[0], -1)


if __name__ == "__main__":
    unittest.main()
