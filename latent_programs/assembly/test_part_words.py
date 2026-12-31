import unittest

import numpy as np

from .part_words import box, frame, pack, unpack


class PartWordTest(unittest.TestCase):
    def test_known_bits(self):
        rows = np.zeros((5, 8), np.int64)
        rows[0] = [1, 2, 3, 4, 5, 6, 2, 45]
        rows[1] = [31, 31, 31, 7, 7, 7, 3, 63]
        first = int("00001000100001110010111010101101", 2)
        wire = first.to_bytes(4, "big") + bytes([255]) * 4 + bytes(12)
        self.assertEqual(pack(rows), wire)
        np.testing.assert_array_equal(unpack(wire), rows)

    def test_roundtrip(self):
        rng = np.random.default_rng(192)
        for _ in range(100):
            wire = rng.bytes(20)
            decoded = unpack(wire)
            self.assertEqual(decoded.shape, (5, 8))
            self.assertEqual(decoded.dtype, np.int64)
            self.assertEqual(pack(decoded.astype(np.uint8)), wire)

    def test_single_voxel_and_full_span(self):
        q = box([[-31 / 32, 31 / 32, 1 / 32]])
        self.assertEqual(q.dtype, np.int64)
        np.testing.assert_array_equal(q, [0, 31, 16, 0, 0, 0])
        c, h = frame(q)
        np.testing.assert_allclose(c, [-31 / 32, 31 / 32, 1 / 32])
        np.testing.assert_allclose(h, [1 / 32] * 3)
        c, h = frame(box([[-31 / 32] * 3, [31 / 32] * 3]))
        np.testing.assert_allclose(c, [1 / 32] * 3)
        np.testing.assert_allclose(h, [1] * 3)

    def test_all_voxel_widths(self):
        maximum = 0
        for k in range(1, 33):
            lo, hi = -31 / 32, -31 / 32 + (k - 1) / 16
            c, h = frame(box([[lo] * 3, [hi] * 3]))
            self.assertLessEqual(abs(c[0] - (lo + hi) / 2), 1 / 32)
            maximum = max(maximum, abs(h[0] * 32 - k) / k)
        self.assertAlmostEqual(maximum, 0.24)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            frame([0, 0, 0, 8, 0, 0])
        for bad in (np.empty((0, 3)), [[np.nan, 0, 0]], [[1, 2]], [1, 2, 3]):
            with self.assertRaises(ValueError):
                box(bad)
        for bad in (b"", bytes(19), bytes(21), "x" * 20, 20):
            with self.assertRaises(ValueError):
                unpack(bad)
        for bad in (np.zeros((5, 8)), np.zeros((4, 8), int), np.full((5, 8), -1)):
            with self.assertRaises(ValueError):
                pack(bad)
        for i, value in enumerate((32, 32, 32, 8, 8, 8, 4, 64)):
            rows = np.zeros((5, 8), int)
            rows[-1, i] = value
            with self.assertRaises(ValueError):
                pack(rows)
