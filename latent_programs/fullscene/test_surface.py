"""Synthetic foreground transfer with no image data or fitted parameters."""

import json
import unittest

import numpy as np

from fullscene.surface import synthesize


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.book = np.zeros((256, 16), np.float32)
        self.params = {"full": np.full(3600, 0.5)}
        self.a = np.full((16, 12, 5), [10, 12, 14, 1, 4], np.uint8)
        self.a[..., 3] = np.arange(192).reshape(16, 12)
        self.a[5, 3, 4] = 0
        self.a[6, 4, 4] = 12
        self.a[7, 5, 4] = 15
        self.b = np.full((10, 17, 5), [27, 20, 15, 3, 10], np.uint8)
        self.am = np.ones((64, 48), np.uint8)
        self.am[:12] = 0
        self.bm = np.ones((40, 68), np.uint8)
        self.bm[:, 48:] = 0

    def run_edit(self, seed=7):
        return synthesize(
            self.a, self.am, self.b, self.bm, seed, self.book, self.params
        )

    def test_transfer_and_protected_details(self):
        inputs = (self.a, self.b, self.am, self.bm)
        before = tuple(a.copy() for a in inputs)
        out, trace = self.run_edit()
        self.assertTrue((out[4:, :, 0] > self.a[4:, :, 0]).all())
        self.assertGreater(trace["changed_rgb"], 0)
        self.assertGreater(trace["changed_gain"], 0)
        self.assertTrue(all(n < 156 for n, _ in trace["branches"]))
        np.testing.assert_array_equal(out[:3], self.a[:3])
        np.testing.assert_array_equal(out[..., 3], self.a[..., 3])
        protected = (self.a[..., 4] == 0) | (self.a[..., 4] >= 10)
        np.testing.assert_array_equal(out[protected, 4], self.a[protected, 4])
        self.assertLessEqual(abs(out[..., 4].astype(int) - self.a[..., 4]).max(), 1)
        self.assertLessEqual(out[..., :3].max(), 31)
        for old, source in zip(before, inputs, strict=True):
            np.testing.assert_array_equal(old, source)
        json.dumps(trace, allow_nan=False)

    def test_seed(self):
        out, trace = self.run_edit()
        other, again = self.run_edit()
        np.testing.assert_array_equal(out, other)
        self.assertEqual(trace, again)
        self.assertFalse(np.array_equal(out, self.run_edit(1)[0]))

    def test_ignore_unselected_donor_cells(self):
        out, _ = self.run_edit()
        self.b[:, 12:, :3] = [0, 0, 31]
        np.testing.assert_array_equal(out, self.run_edit()[0])

    def test_empty_and_invalid_masks(self):
        self.bm.fill(0)
        out, trace = self.run_edit()
        self.assertEqual(trace["changed_rgb"], 0)
        np.testing.assert_array_equal(out, self.a)
        self.assertFalse(np.shares_memory(out, self.a))
        self.am[0, 0] = 255
        with self.assertRaises(ValueError):
            self.run_edit()
        self.am = self.am[:-1]
        with self.assertRaises(ValueError):
            self.run_edit()


if __name__ == "__main__":
    unittest.main()
