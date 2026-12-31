"""Synthetic checks for the exploratory subdivision of a single stroke."""

import unittest

import numpy as np

from partfirst.strokes import sample
from posebank.split import candidates, estimate, partition, sections, split


class SplitTests(unittest.TestCase):
    def setUp(self):
        vertices = np.array(
            [[0, 0], [60, 0], [60, 60], [120, 60], [120, 0], [180, 0]], float
        )
        self.line = sample(vertices) + [32, 67]

    def test_bends_and_coverage(self):
        cuts = partition(self.line)
        np.testing.assert_allclose(cuts, np.arange(6) * 63 / 5, atol=1)
        paths = sections(self.line, cuts)
        self.assertEqual(paths.shape, (5, 64, 2))
        np.testing.assert_allclose(paths[:, 0], self.line[cuts[:-1]])
        np.testing.assert_allclose(paths[:, -1], self.line[cuts[1:]])
        np.testing.assert_allclose(paths[1:, 0], paths[:-1, -1])

    def test_contacts_follow_the_traversal(self):
        def links(line):
            return split({"parts": [{"points": line}], "anchor": 3})["contacts"]

        self.assertEqual(links(self.line), [[i, -1, i + 1, 0] for i in range(4)])
        theta = np.linspace(0, 2 * np.pi, 64)
        loop = 100 * np.column_stack([np.cos(theta), np.sin(theta)]) + 120
        self.assertEqual(links(loop), links(self.line) + [[4, -1, 0, 0]])

    def test_pen_lift_and_reversal(self):
        drawing = [self.line[:32].T.tolist(), self.line[31:][::-1].T.tolist()]
        options = candidates(drawing)
        self.assertEqual([idx for _, idx in options], [[1], [2], [1, -2]])
        base = self.line - 127.5
        cuts = partition(base)
        result = estimate(base, sections(base, cuts), cuts, drawing)
        self.assertIsNotNone(result)
        _, valid, values, info = result
        self.assertEqual(info["signed_pen_ids"], [1, -2])
        self.assertTrue(valid.all())
        self.assertTrue(np.isfinite(values).all())

    def test_far_strokes_stay_separate(self):
        drawing = [[[0, 20], [0, 20]], [[160, 200], [180, 180]]]
        self.assertEqual(len(candidates(drawing)), 2)


if __name__ == "__main__":
    unittest.main()
