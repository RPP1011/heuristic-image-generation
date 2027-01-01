"""Reference-free checks for reflected candidates, rejection and editable siblings."""

import unittest
from unittest.mock import patch

import numpy as np

from . import census_shape as cs
from .coverage_study import census


class CensusTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((120, 160, 3), 120, "u1")
        self.size = np.array([160, 120])
        self.proposal = [40, 34, 3.0, 1.8, 4.3, 6.0, 2.32, 0.25]

    def select(self, rows):
        return cs.select(self.image, self.image.shape[:2], rows)

    def test_mapping_back_inverts_lateral_motion(self):
        peaks = np.array([[4.1, 50, 30, 7.0, 1, 1, 2]])
        checks = np.array([[2.0, 5.0, 2.32, 0.25]])
        with (
            patch.object(cs.gait_shape, "scan", return_value=peaks),
            patch.object(cs.gait_shape, "describe", return_value=None),
            patch.object(cs.gait_shape, "scores", return_value=checks),
        ):
            a = cs.scan(self.image, (120, 160))
        self.assertEqual(len(a), 1)
        np.testing.assert_allclose(a[0], [120, 24, 5.6, 2.0, 4.1, 5.0, 2.32, -0.25])

    def test_duplicate_filter_keeps_the_next_person(self):
        other = self.proposal.copy()
        other[0] += 10
        found = self.select([self.proposal, self.proposal, other])
        rows = cs.insert([], self.size, found, trace=True)
        self.assertEqual([p["role"] for p, q, r in rows], ["person", "person_head"] * 2)
        self.assertEqual([p.get("parent") for p, q, r in rows], [None, 0, None, 2])
        self.assertTrue(
            all(t["rule"] == cs.RULE and t["uncertain"] for _, _, t in rows)
        )
        np.testing.assert_allclose(
            rows[3][1] - rows[1][1], np.tile([10, 0], (9, 1)), atol=1e-8
        )
        self.assertIs(cs.insert(rows, self.size, found), rows)
        record = census({"size": self.size.tolist(), "before": [], "tested": []}, found)
        self.assertEqual(
            record["selected"], [[p, q.tolist(), cs.RULE] for p, q, t in rows]
        )
        self.assertIs(census(record, found), record)

    def test_each_peak_requires_its_own_support(self):
        sibling = self.proposal.copy()
        sibling[0] += 10
        for field, worse in [(2, 1.2), (3, -0.2), (5, 4.0)]:
            weak = sibling.copy()
            weak[field] = worse
            self.assertEqual(len(self.select([self.proposal, weak])), 1)
        sibling[2] = 6.0
        with patch.object(cs, "stance", return_value=-0.3):
            self.assertFalse(self.select([sibling]))
        with patch.object(cs, "stance", return_value=0.3):
            found = self.select([sibling])
            self.assertAlmostEqual(found[0][2]["stance"], 0.3)
        self.assertFalse(self.select([sibling]))

    def test_blank_and_tiny_images(self):
        for shape in [(120, 160), (160, 10), (3, 4)]:
            self.assertFalse(cs.detect(np.zeros((*shape, 3), "u1"), shape))
