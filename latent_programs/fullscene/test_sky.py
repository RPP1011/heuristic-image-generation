"""Seam geometry, locality and deterministic pattern provenance."""

import json
import unittest

import numpy as np

from fullscene.sky import _seam, synthesize


class SkyTests(unittest.TestCase):
    def setUp(self):
        self.grids = np.random.default_rng(75).integers(
            0, [32, 32, 32, 256, 16], (3, 64, 64, 5), dtype=np.uint8
        )

    def test_donors(self):
        before = self.grids.copy()
        result, trace = synthesize(list(self.grids), 14)
        json.dumps(trace, allow_nan=False)
        np.testing.assert_array_equal(self.grids, before)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (64, 64, 5))
        self.assertLessEqual(result[..., :3].max(), 31)
        a, b = trace["sources"]
        self.assertNotEqual(a, b)
        path = np.array(trace["path"])
        self.assertLessEqual(abs(np.diff(path)).max(), 1)
        mask = np.arange(64)[None, :] < path[:, None]
        if trace["axis"] == 0:
            mask = mask.T
        self.assertEqual(trace["cells"], [mask.sum(), (~mask).sum()])
        self.assertGreaterEqual(min(trace["cells"]), 1024)
        donors = np.where(mask[..., None], before[a], before[b])
        np.testing.assert_array_equal(result[..., 3:], donors[..., 3:])
        axis = trace["axis"]
        edges = np.take(result, [0, 1, 62, 63], axis=axis)
        np.testing.assert_array_equal(edges, np.take(donors, [0, 1, 62, 63], axis=axis))
        repeated, t = synthesize(self.grids, 14)
        self.assertEqual(t, trace)
        np.testing.assert_array_equal(repeated, result)
        other, _ = synthesize(self.grids, 15)
        self.assertFalse(np.array_equal(other, result))

    def test_smooth_flat_regions(self):
        self.grids.fill(0)
        self.grids[2, ..., :3] = 31
        result, trace = synthesize(self.grids, 5)
        self.assertIn(2, trace["sources"])
        self.assertGreater(trace["color_adjusted"], 0)
        self.assertLess(
            abs(np.diff(result[..., 0].astype(int), axis=trace["axis"])).max(), 6
        )

    def test_trace_is_legal_path(self):
        cost = np.full((64, 64), 100.0)
        path = np.r_[np.arange(20, 36), np.arange(36, 20, -1)].tolist() * 2
        y = np.arange(64)
        cost[y, path] = cost[y, np.array(path) - 1] = 0
        _, found = _seam(cost, 32)
        np.testing.assert_array_equal(found, path)

    def test_identity_and_invalid_inputs(self):
        identical = [self.grids[0]] * 3
        result, _ = synthesize(identical, 0)
        np.testing.assert_array_equal(result, identical[0])
        for bad in (self.grids[:2], self.grids.astype(float), self.grids + 32):
            with self.assertRaises(ValueError):
                synthesize(bad, 0)
