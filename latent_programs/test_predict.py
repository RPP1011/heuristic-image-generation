import unittest

import numpy as np

from predict import ARMS, RUN, SEEDS, down, infer, library, visible
from summarize_predict import shapes


class TestPrediction(unittest.TestCase):
    def test_shared_leaf(self):
        base = np.load(RUN / "book.npy")
        for seed in SEEDS:
            for arm in ARMS:
                levels = library(arm, seed)
                np.testing.assert_array_equal(levels[0], base)
                for j, b in enumerate(levels[1:], 1):
                    self.assertEqual(b.shape, (256, (4 << j) ** 2))
                    np.testing.assert_allclose((b * b).mean(1), 1, atol=1e-5)
                    self.assertTrue((shapes(b)[0] <= 1.00001).all())

    def test_no_hidden_values(self):
        levels = library("joint")
        for j, b in enumerate(levels[1:], 1):
            s = 4 << j
            x = np.arange(s * s, dtype=np.float32) % 255
            for i in range(5):
                v = visible(s, i)
                self.assertEqual(v.sum(), s * s * 3 // 4)
                with self.assertRaises(ValueError):
                    infer(b, x, s, corner=i)
                _, _, out = infer(b, x[v], s, corner=i)
                np.testing.assert_array_equal(out.ravel()[v], x[v])
            np.testing.assert_array_equal(
                sum((~visible(s, i)).astype(int) for i in range(4)), np.ones(s * s)
            )

    def test_coarse_consistency(self):
        b = library("joint")[2]
        for d in (2, 4):
            coarse = down(120 + 4 * b[55:56], 16, d)
            _, _, out = infer(b, coarse, 16, factor=d)
            np.testing.assert_allclose(
                down(out.reshape(1, -1), 16, d), coarse, atol=3e-5
            )
            self.assertRaises(ValueError, infer, b, b[0], 16, factor=d)

    def test_measurements(self):
        for seed in SEEDS:
            with np.load(RUN / f"predict_scores_{seed}.npz") as archive:
                for arm in ARMS:
                    a = archive[arm]
                    self.assertEqual(a.shape, (4952, 14))
                    self.assertTrue(np.isfinite(a).all() and (a >= 0).all())
                    self.assertLessEqual(a[:, 13].max() + 15, 27648)


class ManualTests(unittest.TestCase):
    def test_edit_is_local(self):
        from manual_case import HAND, write_tree
        from vocabulary import decode

        context = [(29, 161, 10), (21, 102, 14), (21, 208, 13)]
        b = library("joint")[:3]
        codes = [write_tree(context + [leaf]) for leaf in [(14, 232, 13), HAND]]
        self.assertEqual(codes[0][:-29], codes[1][:-29])
        self.assertEqual([len(v) for v in codes], [117, 117])
        x, y = [decode(v, b, 16) for v in codes]
        mask = visible(16, 3)
        delta = (x - y).reshape(-1, 3)
        self.assertFalse(delta[mask].any())
        self.assertTrue(delta[~mask].any())
        with self.assertRaises(ValueError):
            write_tree(context + [(1, 256, 0)])
