import itertools
import unittest
from math import comb

import numpy as np

from .range_words import canonical, pack, unpack

COUNT = comb(528**3 * 64 + 4, 5)


class RangeWordTest(unittest.TestCase):
    def test_extremes(self):
        first = np.zeros((5, 7), np.int64)
        last = np.tile([31, 31, 31, 31, 31, 31, 63], (5, 1))
        for mode in (0, 1):
            for records, rank in ((first, 0), (last, COUNT - 1)):
                word = pack(records, mode)
                self.assertEqual(word, ((mode << 159) + rank).to_bytes(20, "big"))
                decoded, flag = unpack(word)
                self.assertEqual(flag, mode)
                self.assertEqual(decoded.dtype, np.int64)
                np.testing.assert_array_equal(decoded, records)

    def test_order_ties_and_permutations(self):
        records = np.array(
            [
                [1, 0, 0, 1, 0, 0, 4],
                [0, 5, 0, 1, 6, 2, 1],
                [0, 0, 0, 2, 0, 0, 0],
                [1, 0, 0, 1, 0, 0, 4],
                [0, 5, 0, 1, 6, 2, 0],
            ]
        )
        perm = canonical(records)
        np.testing.assert_array_equal(perm, [4, 1, 2, 0, 3])
        word = pack(records)
        for p in itertools.permutations(range(5)):
            self.assertEqual(pack(records[list(p)]), word)
        decoded, _ = unpack(word)
        np.testing.assert_array_equal(decoded, records[perm])
        np.testing.assert_array_equal(decoded[np.argsort(perm)], records)

    def test_consecutive_small_ranks(self):
        rows = np.zeros((5, 7), np.uint8)
        for rank in range(6):
            self.assertEqual(pack(rows), rank.to_bytes(20, "big"))
            if rank < 5:
                rows[4 - rank, 6] = 1

    def test_all_intervals_and_random_codes(self):
        rng = np.random.default_rng(904)
        for lo in range(32):
            for hi in range(lo, 32):
                r = rng.integers(32, size=(5, 7), dtype=np.int64)
                r[0, :3], r[0, 3:6] = lo, hi
                r[:, :3], r[:, 3:6] = (
                    np.minimum(r[:, :3], r[:, 3:6]),
                    np.maximum(r[:, :3], r[:, 3:6]),
                )
                r[:, 6] = rng.integers(64, size=5)
                mode = rng.integers(2)
                decoded, flag = unpack(pack(r, mode))
                self.assertEqual(mode, flag)
                expected = sorted(
                    r.tolist(),
                    key=lambda row: tuple(row[i] for i in (0, 3, 1, 4, 2, 5, 6)),
                )
                np.testing.assert_array_equal(decoded, expected)

    def test_random_valid_words(self):
        rng = np.random.default_rng(104)
        for _ in range(300):
            rank = int.from_bytes(rng.bytes(20), "big") % COUNT
            for mode in (0, 1):
                wire = (rank + (mode << 159)).to_bytes(20, "big")
                self.assertEqual(pack(*unpack(wire)), wire)

    def test_invalid(self):
        records = np.zeros((5, 7), np.int64)
        for mode in (-1, 2, 0.0, None):
            with self.assertRaises(ValueError):
                pack(records, mode)
        bad = [records[:4], records.astype(float), records[:, :6]]
        for col, value in ((0, 1), (3, 32), (6, -1), (6, 64)):
            row = records.copy()
            row[1, col] = value
            bad.append(row)
        for r in bad:
            for func in (pack, canonical):
                with self.assertRaises(ValueError):
                    func(r)
        for item in (
            20,
            "0" * 20,
            bytes(19),
            bytes(21),
            COUNT.to_bytes(20, "big"),
            (COUNT + (1 << 159)).to_bytes(20, "big"),
            bytes([255]) * 20,
        ):
            with self.assertRaises(ValueError):
                unpack(item)
