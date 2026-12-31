"""Synthetic checks for the scorer without downloading simulator data."""

import unittest

import numpy as np

from .test_occlusion_movi import _scene
from .thread_truth import START, probes


class TestThreadTruth(unittest.TestCase):
    def test_selection_and_axis_order(self):
        s = _scene()
        p = probes(s)
        self.assertEqual(p["xy"].shape, (12, 24, 2))
        self.assertEqual(p["dynamic"].sum(), 6)
        self.assertEqual(set(p["labels"]), {1, 2, 3, 4})
        self.assertEqual(len(np.unique(p["clicks"], axis=0)), 12)
        np.testing.assert_allclose(p["xy"][:, START], p["clicks"])
        for (x, y), k in zip(p["clicks"].astype(int), p["labels"], strict=True):
            self.assertTrue((s["seg"][START, y - 1 : y + 2, x - 1 : x + 2] == k).all())
        self.assertTrue(p["visible"][:, START].all())
        self.assertFalse(p["blocked"][:, START].any())

    def test_motion_and_other_object_occlusion(self):
        s = _scene()
        initial = probes(s)
        s["seg"][6] = 1
        s["depth"][6] = 3.0
        s["seg"][7] = 0
        s["depth"][7] = 3.0
        s["depth"][9] = 4.0
        s["pose"][12, 0] = 50
        s["centers"][3, 15, 0] = 0.25
        p = probes(s)
        np.testing.assert_array_equal(initial["clicks"], p["clicks"])
        np.testing.assert_array_equal(p["blocked"][:, 6], p["labels"] != 1)
        self.assertFalse(p["visible"][:, [6, 7, 9, 12]].any())
        self.assertFalse(p["blocked"][:, [7, 9, 12]].any())
        self.assertFalse(p["inside"][:, 12].any())
        self.assertTrue(p["visible"][:, 13].all())
        shift = p["xy"][:, 15, 0] - p["clicks"][:, 0]
        self.assertTrue((shift[p["dynamic"]] > 4.99).all())
        np.testing.assert_allclose(shift[~p["dynamic"]], 0, atol=1e-10)

    def test_small_strata(self):
        s = _scene()
        s["dynamic"][1:] = True
        self.assertEqual(probes(s)["dynamic"].sum(), 12)
        s["seg"][3] = 0
        p = probes(s)
        self.assertEqual(p["xy"].shape, (0, 24, 2))
        self.assertEqual(p["visible"].shape, (0, 24))
        with self.assertRaises(ValueError):
            probes(s, -1)
