import unittest

import numpy as np

from planning.coupled import maximal


class PairedTests(unittest.TestCase):
    def test_transport(self):
        # Exact enumeration of a discrete joint law on two labels, with a third
        # label available only for the target distribution.
        a, b, c = np.indices((4, 4, 4)).reshape(3, -1)
        old = (a >= 2).astype(int)
        p = np.tile([0.5, 0.5, 0], (len(a), 1))
        q = np.tile([0.25, 0.25, 0.5], (len(a), 1))
        u = (np.c_[b, c] + 0.5) / 4
        new = maximal(p, q, old, u)
        np.testing.assert_array_equal(np.bincount(new) / len(new), q[0])
        self.assertEqual(np.mean(old != new), 0.5 * np.abs(p[0] - q[0]).sum())
        np.testing.assert_array_equal(maximal(p, p, old, u), old)
