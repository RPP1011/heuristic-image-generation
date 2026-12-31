"""Synthetic checks that do not access the sketch archives."""

import unittest

import numpy as np

from .score import classify, features, grade, sketch, summarize


class ReaderTest(unittest.TestCase):
    def test_pixels_only_and_chance(self):
        image = sketch([[[8, 60, 30], [40, 40, 10]], [[124], [82]]])
        x = features(image)
        y = features(image[::-1])
        empty = features(np.full((128, 128), 255, np.uint8))
        examples = np.repeat(np.stack([x, y])[:, None, :], 48, axis=1)
        queries = np.stack([x, y, empty])
        scores = classify(queries, examples)
        np.testing.assert_allclose(scores[:, ::-1], classify(queries, examples[::-1]))
        credit, ranks = grade(scores, [0, 1, 1])
        np.testing.assert_allclose(credit, [[1, 1], [1, 1], [.5, 1]])
        np.testing.assert_allclose(ranks, [1, 1, 1.5])

    def test_ties_at_cutoff(self):
        scores = np.zeros((2, 64))
        scores[1, :4] = 1
        scores[1, 4:8] = .5
        credit, ranks = grade(scores, [35, 5])
        np.testing.assert_allclose(credit, [[1 / 64, 5 / 64], [0, .25]])
        np.testing.assert_allclose(ranks, [32.5, 6.5])

    def test_paired_resampling(self):
        values = np.array([[0., 0.], [0., 1.], [1., 1.]])
        result = summarize({"a": values, "b": values.copy()}, [0, 1, 2], np.random.default_rng(0))
        gap = result["pairs"][0]["left_minus_right"]
        for metric in ("top1", "top5"):
            self.assertEqual(gap[metric]["ci95"], [0., 0.])
            self.assertEqual(gap[metric]["estimate"], 0.)


if __name__ == "__main__":
    unittest.main()
