"""Only the frozen weights are needed to run these tests."""

import unittest

import numpy as np

from planning.model import Planner
from planning.wordfield import field, generate, replay
from planning.wordfield_compare import alignment, region


class WordFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Planner()

    def test_repeatable_and_noun_dependent(self):
        g, _ = field(self.model.prior, "a giraffe", 0)
        self.assertEqual(g.shape, (8, 8, 3))
        self.assertEqual(g.dtype, np.uint8)
        np.testing.assert_array_equal(g, field(self.model.prior, "giraffe", 0)[0])
        self.assertFalse(np.array_equal(g, field(self.model.prior, "a horse", 0)[0]))
        with self.assertRaises(ValueError):
            field(self.model.prior, "?", 0)

    def test_replay_root_only_and_guided(self):
        layouts = self.model.prior.layouts.copy()
        a, p = generate(self.model, "a giraffe", 0, guided=False)
        b, q = generate(self.model, "a giraffe", 0)
        self.assertEqual(p["root_rgb"], q["root_rgb"])
        self.assertNotEqual(p["splits"], q["splits"])
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(a, replay(self.model, p))
        np.testing.assert_array_equal(b, replay(self.model, q))
        np.testing.assert_array_equal(self.model.prior.layouts, layouts)

    def test_scorer_removes_row_means(self):
        x = np.random.default_rng(11).normal(size=(4, 8, 8, 3))
        y = x + np.arange(8)[None, :, None, None] * 10
        score = alignment(region(x, "within_row"), region(y, "within_row"))
        self.assertEqual(score["correct"], 4)
        self.assertAlmostEqual(score["mean_similarity"], 1)
