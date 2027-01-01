"""Controls for reusable boundary and field measurements."""

import unittest

import numpy as np

from shared_vocab.horizon_features import candidates


class HorizonTests(unittest.TestCase):
    def test_flat_and_full_texture_abstain(self):
        self.assertEqual(candidates(np.full((120, 160), 200, "u1")), [])
        self.assertEqual(candidates(np.ones((5, 5), "u1")), [])
        noise = np.random.default_rng(50).integers(0, 240, (120, 160), dtype="u1")
        self.assertEqual(candidates(noise), [])

    def test_geometry_survives_contrast_reversal(self):
        x = np.arange(160)
        gray = np.where(np.arange(120)[:, None] < 33 + x // 8, 220, 30).astype("u1")
        [(polygon, v)] = candidates(gray)
        [(negative, d)] = candidates(255 - gray)
        np.testing.assert_allclose(negative, polygon)
        self.assertGreater(v["boundary_intensity_drop"], 160)
        self.assertLess(d["boundary_intensity_drop"], -160)
        self.assertAlmostEqual(v["area_fraction"], 0.35, delta=0.035)
        self.assertTrue(all(np.isfinite(a) for a in v.values()))
        self.assertNotIn("score", v)
        self.assertNotIn("role", v)
        self.assertLessEqual(len(polygon), 12)

    def test_vertical_support_and_depth_shift(self):
        gray = np.full((120, 160), 182, "u1")
        gray[48:] = np.tile([78, 78, 34, 34], 40)
        [(q, vertical)] = candidates(gray)
        self.assertGreater(vertical["outer_vertical_fraction"], 0.85)
        shifted = gray.copy()
        shifted[48:70] = 182
        [(new, t)] = candidates(shifted)
        self.assertGreater(t["area_fraction"], vertical["area_fraction"] + 0.15)
        self.assertGreater(new[:, 1].max(), q[:, 1].max() + 17)

    def test_depth_does_not_wrap(self):
        gray = np.full((600, 300), 215, "u1")
        gray[345:] = 25
        [(q, t)] = candidates(gray)
        self.assertAlmostEqual(q[:, 1].max(), 345, delta=3)
        self.assertAlmostEqual(t["area_fraction"], 345 / 600, delta=0.01)
