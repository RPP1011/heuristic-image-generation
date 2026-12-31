"""Synthetic boundary tests. No drawing archive is read by these tests."""

import unittest

import numpy as np

from .completion import (
    METHODS,
    Bank,
    frame,
    hide_index,
    predict,
    proximity,
    sample,
    summarize,
    survivors,
    truth,
)


class CompletionTest(unittest.TestCase):
    def setUp(self):
        self.drawing = [
            [[0, 50, 100], [0, 0, 0]],
            [[10, 10], [0, 80]],
            [[70, 95, 79], [50, 60, 74]],
        ]
        template = [np.asarray(curve, float).T for curve in self.drawing]
        self.banks = {
            "adaptive": Bank(template),
            "anchor": Bank(template),
            "retrieval": Bank(template, training=[template, template[::-1]]),
            "exchanged": Bank([template[2]]),
        }

    def test_hidden_geometry_cannot_affect_any_proposal(self):
        index = hide_index("test", "item", 3, len(self.drawing))
        reference = survivors(self.drawing, index)
        expected, slot = predict(reference, self.banks, 0)
        self.assertEqual(set(expected), set(METHODS))
        for replacement in (None, [[-1e6, 1e7], [-1e9, 1e8]], object()):
            edited = list(self.drawing)
            edited[index] = replacement
            visible = survivors(edited, index)
            output, chosen = predict(visible, self.banks, 0)
            self.assertEqual(chosen, slot)
            for method in METHODS:
                np.testing.assert_array_equal(output[method], expected[method])

    def test_order_and_transform_independence(self):
        a = survivors(self.drawing, 2)
        b = survivors([None, self.drawing[1], self.drawing[0]], 0)
        expected, i = predict(a, self.banks, 0)
        actual, j = predict([3 * v + [800, 900] for v in b], self.banks, 0)
        self.assertEqual(i, j)
        for key in METHODS:
            np.testing.assert_allclose(expected[key], actual[key], atol=1e-7)
        self.assertAlmostEqual(
            proximity(expected["adaptive"][0], truth(a, self.drawing[2])), 1.0
        )

    def test_hidden_target_is_never_clipped(self):
        visible = survivors(self.drawing, 2)
        distant = truth(visible, [[800, 1200], [300, 900]])
        self.assertGreater(distant.max(), 255)
        self.assertIsNone(frame([np.zeros((2, 2))]))
        self.assertLess(proximity(sample(visible[0]), distant), 1e-6)

    def test_paired_intervals_weight_nouns_equally(self):
        rows = {
            v: {
                "eligible": int(v * 37) + 1,
                "excluded": {"single": 0, "no_span": 0},
                "unmatched_fallback": False,
                "scores": dict.fromkeys(METHODS, v),
            }
            for v in (0.0, 1.0)
        }
        stats = summarize(rows, np.random.default_rng(1))
        self.assertEqual(stats["score"]["adaptive"]["mean"], 0.5)
        for result in stats["adaptive_minus"].values():
            self.assertEqual(set(result.values()), {0.0})


if __name__ == "__main__":
    unittest.main()
