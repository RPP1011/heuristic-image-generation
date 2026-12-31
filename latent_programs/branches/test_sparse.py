"""Synthetic checks for sparse rates, placement and source-ID alignment."""

import json
import unittest

import numpy as np

import codec
from branches.sparse import _align, rates, report, variants


class SparseTests(unittest.TestCase):
    def setUp(self):
        self.grids = np.random.default_rng(5).integers(
            32, size=(2, 32, 32, 5), dtype=np.uint8
        )
        self.grids[..., 4] %= 16

    def test_rates(self):
        cases = rates()
        self.assertEqual(cases["full"]["bits"], 27 * 1024)
        self.assertEqual(cases["slots_0"]["bits"], 15 * 1024)
        self.assertEqual(cases["slots_64"]["bits"], 15 * 1024 + 64 * (10 + 12))
        self.assertEqual(cases["slots_512"]["bits"], 15 * 1024 + 1024 + 12 * 512)
        self.assertEqual(cases["fixed_64"]["bits"], 15 * 64 + 12 * 1024)
        self.assertEqual(cases["adaptive_64"]["bits"], cases["fixed_64"]["bits"] + 127)

    def test_ties_and_preservation(self):
        self.grids[..., 4] = 2
        self.grids[:, -1, -1, 4] = 15
        original = self.grids.copy()
        results = dict(variants(self.grids))
        np.testing.assert_array_equal(self.grids, original)
        self.assertEqual(set(results), set(rates()))
        for key, grid in results.items():
            if key.startswith("slots_"):
                count = rates()[key]["slots"]
                np.testing.assert_array_equal(grid[..., :3], original[..., :3])
                wanted = np.zeros((2, 1024, 2), np.uint8)
                if count:
                    slots = original[..., 3:].reshape(2, 1024, 2)
                    wanted[:, : count - 1] = slots[:, : count - 1]
                    wanted[:, -1] = slots[:, -1]
                np.testing.assert_array_equal(grid[..., 3:].reshape(2, 1024, 2), wanted)
            else:
                np.testing.assert_array_equal(grid[..., 3:], original[..., 3:])

    def test_fixed_geometry(self):
        results = dict(variants(self.grids))
        for m, h, w in [(1, 32, 32), (64, 4, 4), (256, 2, 2), (512, 2, 1)]:
            source = self.grids[..., :3].reshape(2, 32 // h, h, 32 // w, w, 3)
            expected = (
                np.rint(source.mean(axis=(2, 4))).repeat(h, axis=1).repeat(w, axis=2)
            )
            np.testing.assert_array_equal(results[f"fixed_{m}"][..., :3], expected)

    def test_adaptive_isolates_singleton(self):
        self.grids[..., :3] = 7
        self.grids[0, 4, 5, :3] = 29
        self.grids[1, 30, 0, :3] = 0
        results = dict(variants(self.grids))
        np.testing.assert_array_equal(results["adaptive_64"], self.grids)
        self.assertFalse(np.array_equal(results["fixed_64"], self.grids))

    def test_alignment_and_scoring(self):
        ids = np.array([31, 12])
        source = np.array([12, 31])
        aligned = _align(ids, source, self.grids)
        np.testing.assert_array_equal(aligned, self.grids[::-1])
        with self.assertRaises(ValueError):
            _align(np.array([10]), source, self.grids)
        book = codec.manual()
        rgb = np.rint(codec.render(aligned, book)).astype(np.uint8)
        result = report(ids, aligned, rgb, book)
        json.dumps(result, allow_nan=False)
        self.assertEqual(
            result["overall"]["full"], {"psnr_db": None, "mae": 0, "luma_ssim": 1}
        )
        self.assertEqual([row[0] for row in result["per_image"]], ids.tolist())
        self.assertEqual(len(result["per_image"][0]), len(result["per_image_columns"]))
