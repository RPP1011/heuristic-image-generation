"""Ridge candidates are independent of any upstream object or neighboring patch."""

import unittest

import numpy as np

from .ridge_features import candidates


def horizontal(positions=(35, 91), pitch=2):
    grid = np.full((108, 144), 90, "u1")
    for x in positions:
        levels = 145 + 28 * np.sin(np.arange(46)[:, None] * 2 * np.pi / pitch + 0.5)
        grid[32:78, x : x + 15] = levels
    return grid


class TestRidgeFeatures(unittest.TestCase):
    def test_isolated(self):
        single = candidates(horizontal((35,)))
        self.assertEqual(len(single), 1)
        pair = candidates(horizontal())
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair[0][1], single[0][1])
        np.testing.assert_allclose(pair[0][0], single[0][0])
        np.testing.assert_allclose(pair[1][0], pair[0][0] + [56, 0])
        for q, f in pair:
            self.assertTrue(all(np.isfinite(x) for x in f.values()))
            self.assertFalse({"score", "role", "label", "parent"} & set(f))
            self.assertLessEqual(len(q), 12)

    def test_pitch_and_polarity(self):
        for pitch in (2, 4, 5):
            grid = horizontal((35,), pitch)
            [(q, f)] = candidates(grid)
            [(inverse, features)] = candidates(255 - grid)
            np.testing.assert_allclose(q, inverse)
            self.assertEqual(f["pitch"], pitch)
            self.assertAlmostEqual(f["left_drop"], -features["left_drop"])
            self.assertGreater(f["longitudinal_change"], f["transverse_change"])

    def test_unsupported_textures(self):
        a = np.full((84, 132), 128, "u1")
        self.assertFalse(candidates(a))
        a[40:43] = 230
        self.assertFalse(candidates(a))
        self.assertFalse(candidates(horizontal().T))
        self.assertFalse(candidates(a[:5]))


if __name__ == "__main__":
    unittest.main()
