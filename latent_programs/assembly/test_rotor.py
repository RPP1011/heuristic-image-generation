"""Synthetic orientation tests and a reproducible distribution of codec errors."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .rotor import angle, pack_rotation, unpack_rotation


def random_errors():
    matrices = Rotation.random(10000, random_state=482).as_matrix().transpose(0, 2, 1)
    return np.array([angle(r, unpack_rotation(pack_rotation(r))) for r in matrices])


class TestRotor(unittest.TestCase):
    def test_identity_and_byte_layout(self):
        packed = pack_rotation(np.eye(3))
        self.assertIsInstance(packed, bytes)
        self.assertEqual(packed, b"\0\0\0\xc0")
        np.testing.assert_array_equal(unpack_rotation(packed), np.eye(3))

    def test_all_indices_and_ties(self):
        for index, q in enumerate(np.eye(4)):
            r = Rotation.from_quat(q).as_matrix().T
            packed = pack_rotation(r)
            self.assertEqual(int.from_bytes(packed, "little") >> 30, index)
            self.assertAlmostEqual(angle(r, unpack_rotation(packed)), 0)
        for q in (
            [0.5, -0.5, 0.5, -0.5],
            [0.49999, 0.5, 0.50001, 0.5],
            [-0.71, 0.23, 0.21, 0.25],
        ):
            r = Rotation.from_quat(q).as_matrix().T
            decoded = unpack_rotation(pack_rotation(r))
            self.assertLess(angle(r, decoded), 0.3)
            self.assertAlmostEqual(np.linalg.det(decoded), 1)
            np.testing.assert_allclose(decoded.T @ decoded, np.eye(3), atol=1e-12)

    def test_row_direction(self):
        # Explicit word for a positive quarter turn around z with w omitted.
        word = (3 << 30) | (511 << 20)
        decoded = unpack_rotation(word.to_bytes(4, "little"))
        np.testing.assert_allclose(np.array([1, 0, 0]) @ decoded, [0, 1, 0], atol=1e-12)
        negative = pack_rotation(decoded.T)
        self.assertLess(angle(decoded.T, unpack_rotation(negative)), 1e-8)
        self.assertAlmostEqual(angle(decoded, decoded.T), 180)

    def test_small_and_large_angles(self):
        for degrees in (1e-8, 32.0, 179.999, 180.0):
            r = Rotation.from_euler("y", degrees, degrees=True).as_matrix().T
            self.assertAlmostEqual(angle(np.eye(3), r), degrees, places=9)
            self.assertAlmostEqual(angle(r, np.eye(3)), degrees, places=9)

    def test_invalid_matrices(self):
        for bad in (
            np.eye(2),
            np.zeros((3, 3)),
            np.diag([-1, 1, 1]),
            np.diag([1, 2, 0.5]),
            np.diag([1, 1, np.inf]),
            np.full((3, 3), np.nan),
            np.eye(3, dtype=complex),
        ):
            with self.assertRaises(ValueError):
                pack_rotation(bad)
            with self.assertRaises(ValueError):
                angle(np.eye(3), bad)

    def test_invalid_words(self):
        for bad in (
            b"",
            b"123",
            b"12345",
            "1234",
            1234,
            (512 << 10).to_bytes(4, "little"),
            (511 + (511 << 10)).to_bytes(4, "little"),
        ):
            with self.assertRaises(ValueError):
                unpack_rotation(bad)

    def test_random(self):
        self.assertLess(random_errors().max(), 0.3)


if __name__ == "__main__":
    errors = random_errors()
    print("10,000 rotations, degrees, mean / median / p95 / p99 / max")
    print(errors.mean(), np.percentile(errors, [50, 95, 99, 100]))
