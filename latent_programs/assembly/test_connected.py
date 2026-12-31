"""Structural guarantees for the local resampler, using artificial densities."""

import unittest
from types import SimpleNamespace

import numpy as np

from . import connected
from .range_program import decode, frame
from .range_words import pack, unpack


class ResamplingTest(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(bank=np.ones((64, 12**3), "f"))
        self.records = np.array(
            [
                [0, 0, 0, 12, 31, 31, 1],
                [13, 1, 1, 18, 31, 31, 2],
                [22, 0, 20, 31, 9, 31, 3],
                [22, 22, 0, 31, 31, 31, 4],
                [31, 0, 0, 31, 0, 0, 5],
            ]
        )

    def test_addresses_counts_and_boxes(self):
        for mode in (0, 1):
            raw = pack(self.records[::-1], mode)
            records, _ = unpack(raw)
            expected, labels = decode(self.model, raw)
            actual, ids = connected.decode(self.model, raw)
            self.assertEqual(actual.shape, (2048, 3))
            np.testing.assert_array_equal(ids, labels)
            np.testing.assert_array_equal(actual, connected.decode(self.model, raw)[0])
            different = np.any(actual != expected, axis=1)
            self.assertTrue(different.any())
            for j, r in enumerate(records):
                part = actual[ids == j]
                mid, half = frame(r)
                self.assertTrue((np.abs(part - mid) <= half).all())
                self.assertLessEqual(different[ids == j].sum(), max(1, len(part) // 20))

    def test_isolated_tiny_boxes_unchanged(self):
        records = np.array([[i] * 6 + [i] for i in [0, 5, 10, 15, 20]])
        raw = pack(records)
        np.testing.assert_array_equal(
            connected.decode(self.model, raw)[0], decode(self.model, raw)[0]
        )

    def test_resampling_uses_existing_density_support(self):
        self.model.bank[:, ::2] = 0
        r = self.records[0]
        mid, half = frame(r)
        sample = connected._proposals(self.model, r, 512)
        # Record 0 has long Y and Z axes, so canonical Z is world X.
        last = np.floor(((sample[:, 0] - mid[0]) / half[0] + 1) * 6).astype(int)
        self.assertTrue(np.all(last % 2 == 1))

    def test_invalid_code(self):
        with self.assertRaises(ValueError):
            connected.decode(self.model, b"")


if __name__ == "__main__":
    unittest.main()
