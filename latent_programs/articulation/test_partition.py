"""Synthetic silhouettes. None require cached actor data."""

import unittest

import numpy as np

from articulation.partition import LINKS, partition


class TestPartition(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((90, 85), bool)
        self.pose = np.zeros((17, 3))
        # Face, torso, extended arms, legs and feet.
        self.mask[6:19, 35:50] = True
        self.mask[18:53, 30:55] = True
        self.mask[19:26, 3:82] = True
        self.mask[52:84, 29:39] = True
        self.mask[52:84, 46:56] = True
        self.mask[78:84, 23:37] = True
        self.mask[78:84, 49:62] = True
        self.pose[:5] = [
            [42, 13, 2],
            [40, 11, 2],
            [44, 11, 2],
            [37, 13, 2],
            [47, 13, 2],
        ]
        for root, x, direction in [(5, 33, -1), (6, 51, 1)]:
            self.pose[root : root + 5 : 2] = [
                [x + direction * i * 13, 22, 2] for i in range(3)
            ]
            self.pose[root + 6 : root + 11 : 2] = [[x, y, 2] for y in (49, 65, 80)]

    def test_side_labels_and_extremities(self):
        pose = self.pose.copy()
        mask = self.mask.copy()
        labels = partition(mask, pose)
        self.assertEqual(labels.dtype, np.int32)
        np.testing.assert_array_equal(labels == -1, mask == 0)
        np.testing.assert_array_equal(mask, self.mask)
        np.testing.assert_array_equal(pose, self.pose)
        self.assertEqual(set(np.unique(labels)), {-1, 0, *LINKS})
        for idx in LINKS:
            x, y = np.rint((pose[idx] + pose[idx - 2])[:2] / 2).astype(int)
            self.assertEqual(labels[y, x], idx)
        self.assertEqual([labels[22, x] for x in (4, 80)], [9, 10])
        self.assertEqual([labels[82, x] for x in (24, 61)], [15, 16])
        self.assertTrue((labels[7:17, 36:49] == 0).all())
        self.assertEqual(labels[37, 44], 0)
        self.assertEqual(labels[22, 33], 0)

    def test_face_core_beats_projected_forearm(self):
        self.pose[7] = [33, 14, 2]
        self.pose[9] = [52, 14, 2]
        labels = partition(self.mask, self.pose)
        self.assertTrue((labels[13:15, 40:44] == 0).all())

    def test_crossing_prefers_visible_forearm(self):
        mask = np.ones_like(self.mask)
        self.pose[7:11] = [[25, 27, 1], [59, 27, 2], [59, 43, 1], [25, 43, 2]]
        labels = partition(mask, self.pose)
        self.assertEqual(labels[35, 42], 10)
        self.pose[7:11, 2] = [2, 1, 2, 1]
        labels = partition(mask, self.pose)
        self.assertEqual(labels[35, 42], 9)

    def test_hole_and_unsupported_island(self):
        self.mask[19:26, 12:17] = False
        self.mask[21:23, 14:16] = True
        self.mask[60:68, 48:51] = False
        labels = partition(self.mask, self.pose)
        self.assertTrue((labels[21:23, 14:16] == 0).all())
        self.assertEqual(labels[22, 5], 9)
        self.assertTrue((labels[60:68, 48:51] == -1).all())
        self.assertEqual(labels[80, 54], 16)

    def test_no_shortcut_through_air(self):
        # A strip adjacent to the hand connects only to the torso.
        self.mask[27:29, 4:31] = True
        labels = partition(self.mask, self.pose)
        self.assertEqual(labels[27, 5], 0)
        self.assertEqual(labels[25, 5], 9)

    def test_missing_and_degenerate_links(self):
        self.pose[9] = [np.nan, 2, 0]
        self.pose[16] = self.pose[14]
        labels = partition(self.mask, self.pose)
        self.assertFalse(np.isin(labels, [9, 16]).any())
        empty = partition(self.mask, np.zeros_like(self.pose))
        np.testing.assert_array_equal(empty, np.where(self.mask, 0, -1))
        self.assertTrue((partition(~np.ones_like(self.mask), self.pose) == -1).all())
        with self.assertRaises(ValueError):
            partition(self.mask, self.pose[:12])
