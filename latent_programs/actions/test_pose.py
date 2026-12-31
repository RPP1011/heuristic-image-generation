"""Synthetic, already normalized COCO-17 keypoints."""

import unittest

import numpy as np

from actions.pose import flip_pose, pose_error


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.query = np.zeros((17, 3))
        self.query[5:9] = [
            [0.2, 0.25, 2],
            [0.75, 0.2, 2],
            [0.1, 0.45, 2],
            [0.94, 0.15, 2],
        ]

    def test_involution_and_semantic_swap(self):
        q = self.query.copy()
        q[0] = [0.28, 0.12, 2]
        q[7, 2] = 1
        q[15] = [0.24, 0.91, 2]
        original = q.copy()
        r = flip_pose(q)
        np.testing.assert_allclose(
            r[[0, 8, 16]], [[0.72, 0.12, 2], [0.9, 0.45, 1], [0.76, 0.91, 2]]
        )
        np.testing.assert_array_equal(r[15], [0, 0, 0])
        np.testing.assert_array_equal(q, original)
        np.testing.assert_allclose(flip_pose(r), q)
        np.testing.assert_allclose(flip_pose(np.stack([q, r])), [r, q])

    def test_orientation_retrieval_and_no_mutation(self):
        q = self.query
        altered = q.copy()
        altered[8, 1] += 0.45
        bank = np.stack([q, flip_pose(q), altered])
        before = bank.copy()
        d, f = pose_error(q, bank)
        np.testing.assert_allclose(d[:2], 0, atol=1e-12)
        np.testing.assert_array_equal(f[:2], [False, True])
        self.assertGreater(d[2], 0)
        np.testing.assert_array_equal(bank, before)

    def test_occluded_weight_and_outlier_cap(self):
        q = self.query
        b = q.copy()
        b[7, 1] = 0.5
        c = b.copy()
        c[7, 2] = 1
        d, f = pose_error(q, [b, c])
        np.testing.assert_array_equal(f, False)
        np.testing.assert_allclose(d, [0.05 / 4, 0.05 / 7])
        b[7, 1] = 1.0
        d, f = pose_error(q, [b])
        self.assertAlmostEqual(d[0], 0.5 / 4)

    def test_missing_coverage_and_nonfinite(self):
        rich = self.query.copy()
        rich[9:11] = [[0.05, 0.19, 2], [0.8, 0.52, 2]]
        partial = rich.copy()
        partial[9, 0] = np.nan
        partial[10, 1] = np.inf
        with np.errstate(all="raise"):
            d, _ = pose_error(rich, [rich, partial, self.query])
            np.testing.assert_allclose(d, [0, 0.1 * 2 / 6, 0.1 * 2 / 6])
            np.testing.assert_array_equal(pose_error(self.query, [rich])[0], [0])

    def test_shared_count_is_checked_in_both_views(self):
        q = np.zeros_like(self.query)
        q[[5, 7, 9, 11]] = [[0.1, 0.3, 2], [0.2, 0.4, 2], [0.9, 0.1, 1], [0.5, 0.6, 2]]
        right = flip_pose(q)
        short = q.copy()
        short[5] = 0
        extra = short.copy()
        extra[13] = [0.1, 0.8, 2]
        d, flip = pose_error(q, [right, short, extra])
        self.assertAlmostEqual(d[0], 0)
        self.assertTrue(np.isinf(d[1:]).all())
        np.testing.assert_array_equal(flip, [True, False, False])
        for bad in [short, np.zeros_like(q)]:
            d, flip = pose_error(bad, [q, right])
            self.assertTrue(np.isinf(d).all())
            self.assertFalse(flip.any())

    def test_reduced_face_weight_and_ties(self):
        q = np.full((17, 3), 0.5)
        q[:, 2] = 2
        face = q.copy()
        face[:5, 1] += 0.2
        elbow = q.copy()
        elbow[7, 1] += 0.2
        d, f = pose_error(q, [face, elbow])
        self.assertAlmostEqual(d[0], d[1])
        self.assertFalse(f.any())

    def test_empty_and_shape_errors(self):
        d, f = pose_error(self.query, np.empty((0, 17, 3)))
        self.assertEqual(d.shape, (0,))
        self.assertEqual(f.dtype, np.bool_)
        with self.assertRaises(ValueError):
            pose_error(self.query, self.query)
        with self.assertRaises(ValueError):
            flip_pose(np.zeros((16, 3)))
