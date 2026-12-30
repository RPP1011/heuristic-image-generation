import json
import unittest

import numpy as np

from build_evolution import revision
from vocabulary import RUN, assemble, books, decode, encode_tree, quadrants


class VocabularyTests(unittest.TestCase):
    def test_spatial_order(self):
        x = np.arange(64)[None]
        a = quadrants(x)
        np.testing.assert_array_equal(a[0, :, 0], [0, 4, 32, 36])
        np.testing.assert_array_equal(x, assemble(a))

    def test_tree(self):
        b = books()
        children = np.zeros((2, 2, 8), dtype=int)
        children[..., 1:4] = 16
        children[0, 1, 0] = 1
        children[0, 1, 4:6] = [101, 6]
        children[1, 0, 0] = 2
        children[1, 0, 4:8] = [101, 6, 216, 7]
        root = np.array([[[-1, 0, 0, 0, 0, 0]]])
        bits = encode_tree([children, root], 1)
        self.assertEqual(len(bits), 1 + 16 + 29 + 41 + 16)
        a = decode(bits, b[:2], 8)
        rec = decode(bits, b[:2], 8, residual=revision(3)[1])
        np.testing.assert_array_equal(rec[:4], a[:4])
        np.testing.assert_array_equal(rec[:, 4:], a[:, 4:])
        self.assertGreater(np.abs(rec - a).max(), 1)
        root[0, 0] = [1, 10, 10, 10, 235, 3]
        bits = encode_tree([children, root], 1)
        self.assertEqual(len(bits), 29)
        np.testing.assert_allclose(
            decode(bits, b[:2], 8)[..., 0],
            10 * 255 / 31 + 3 * b[1][235].reshape(8, 8),
            atol=1e-5,
        )
        with self.assertRaises(ValueError):
            decode(bits + "0", b[:2], 8)

    def test_lineage(self):
        with np.load(RUN / "vocabulary.npz") as v:
            for j, key, child in [(1, 235, 101), (2, 86, 235), (3, 117, 86)]:
                self.assertTrue((v[f"g{j}"][key, :, 0] == child).all())
        for table in books() + revision(3)[0] + [revision(3)[1]]:
            np.testing.assert_allclose((table**2).mean(1), 1, atol=1e-5)
            np.testing.assert_allclose(table.mean(1), 0, atol=1e-5)

    def test_budget(self):
        charges = {
            "g1": 5,
            "g2": 10,
            "g3": 15,
            "r1": 22,
            "r2": 22,
            "r3": 22,
            "resize_second": 7,
            "second_only": 22,
            "parents_only": 15,
        }
        for path in ["evolution", "revision", "reduced"]:
            cap = 22118 if path == "reduced" else 27648
            for name, values in np.load(RUN / f"{path}_scores.npz").items():
                if name == "ids":
                    self.assertEqual(len(set(values)), 4952)
                    continue
                self.assertEqual(values.shape, (4952, 2))
                self.assertTrue(np.isfinite(values).all())
                self.assertLessEqual(values[:, 0].max() + charges.get(name, 0), cap)

    def test_partition(self):
        for counts in json.loads((RUN / "evolution.json").read_text())[
            "usage"
        ].values():
            self.assertEqual(
                sum(sum(row[:257]) * 4**j for j, row in enumerate(counts)), 4952 * 1024
            )
