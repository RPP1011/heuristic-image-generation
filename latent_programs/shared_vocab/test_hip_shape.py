"""Controls for the experimental stance adjustment kept out of default inference."""

import unittest

import numpy as np

from .hip_shape import align


class HipTest(unittest.TestCase):
    def test_paired_repair_only(self):
        body = np.array(
            [
                [20, 24],
                [16, 28],
                [15, 37],
                [18, 42],
                [18, 50],
                [34, 50],
                [34, 42],
                [37, 37],
                [36, 28],
                [32, 24],
            ]
        )

        def leg(s, center):
            return np.array(
                [
                    [center + s * x, y]
                    for x, y in (
                        (0, 50),
                        (1, 58),
                        (2, 66),
                        (3, 78),
                        (8, 78),
                        (7, 66),
                        (6, 58),
                        (6, 50),
                    )
                ]
            )

        dims = np.array([100, 100])

        def family(center):
            return [({"role": "person"}, body, "test")] + [
                ({"role": "leg", "parent": 0}, leg(s, center), "test") for s in [-1, 1]
            ]

        original = family(34)
        fixed = align(original, dims)
        self.assertIs(original[0], fixed[0])
        for j in [1, 2]:
            np.testing.assert_array_equal(fixed[j][1][:, 1], original[j][1][:, 1])
            self.assertEqual(fixed[j][1][0, 0], 26)
            self.assertEqual(original[j][1][0, 0], 34)
            self.assertEqual(fixed[j][0]["parent"], 0)
        for control in (original[:2], family(26), fixed):
            self.assertIs(align(control, dims), control)
