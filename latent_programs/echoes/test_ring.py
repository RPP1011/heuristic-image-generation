import unittest

import numpy as np

from .ring import predict, search


class Masking(unittest.TestCase):
    def test_leakage(self):
        a = np.random.default_rng(2).integers(0, 32, (32, 32, 3), dtype="u1")
        for y, x in [(2, 2), (12, 15), (26, 26)]:
            points = np.array([[y, x]])
            b = a.copy()
            b[y : y + 4, x : x + 4] = 31 - a[y : y + 4, x : x + 4]
            for v, w in zip(
                search(a, points, direct=True),
                search(b, points, direct=True),
                strict=True,
            ):
                for u, t in zip(v, w, strict=True):
                    np.testing.assert_array_equal(u, t)
                np.testing.assert_array_equal(
                    predict(a, points, v, 31), predict(b, points, w, 31)
                )
                self.assertTrue((np.abs(v[0] - points) >= 6).any(-1).all())
