"""Local measurements, independent figures, occlusion order and editable families."""

import json
import unittest

import numpy as np

from . import gait_shape as gs
from .coverage_study import walkers


class Gait(unittest.TestCase):
    def setUp(self):
        self.size = np.array([160, 112])
        self.peaks = np.asarray(
            [[4.5, 70, 30, 11, 1.5, 1.3, 1.7], [4.4, 89, 30, 11, 1.6, 1.2, 1.6]]
        )
        self.scores = np.asarray([[5.7, 6.5, 2.22, 0.27], [4.9, 3.8, 2.1, -0.32]])
        self.pairs = gs.select(self.size[::-1], self.peaks, self.scores)

    def test_local_extent(self):
        self.assertEqual(len(self.pairs), 2)
        a, b = [parts for _, parts, _ in self.pairs]
        self.assertGreater(a[0][1][:, 1].max(), b[0][1][:, 1].max())
        self.assertAlmostEqual(a[1][1][:, 0].min() * 160, 64.5)
        self.assertAlmostEqual(b[0][1][:, 0].max() * 160, 89 + 11 * (1.05 - 0.32))
        for name, q in a + b:
            self.assertTrue(((0 <= q) & (q <= 1)).all())
            self.assertLessEqual(len(q), 12)

    def test_both_paths_keep_neighbors(self):
        rows = gs.insert([], self.size, self.pairs, trace=True)
        self.assertEqual(
            [part.get("parent") for part, _, _ in rows], [None, 0, None, 2]
        )
        self.assertIs(gs.insert(rows, self.size, self.pairs), rows)
        empty = {"size": self.size.tolist(), "before": [], "tested": []}
        other = walkers(empty, self.pairs)
        self.assertIs(walkers(other, self.pairs), other)
        self.assertEqual(
            json.loads(json.dumps(other["selected"])),
            [[p, q.tolist(), t["rule"]] for p, q, t in rows],
        )
        self.assertTrue(all(t["uncertain"] for _, _, t in rows))

    def test_foreground_keeps_ownership(self):
        q = np.array([[15, 26], [20, 26], [20, 38], [15, 38]])
        rows = [
            (p, q, "old")
            for p in [
                {"role": "wall"},
                {"role": "person"},
                {"role": "person_head", "parent": 1},
            ]
        ]
        group = gs.insert(rows, self.size, self.pairs)
        self.assertEqual(
            [part.get("parent") for part, _, _ in group],
            [None, None, 1, None, 3, None, 5],
        )
        self.assertEqual(rows[-1][0]["parent"], 1)
        self.assertIs(group[-1][1], q)
        self.assertEqual(len(gs.insert(rows[:1] * 95, self.size, self.pairs)), 95)

    def test_weak_single_requires_an_independent_neighbor(self):
        weak = self.scores.copy()
        weak[:, 0] = 1.15
        self.assertEqual(gs.select(self.size[::-1], self.peaks[:1], weak[:1]), [])
        self.assertEqual(len(gs.select(self.size[::-1], self.peaks, weak)), 2)
        collapsed = self.peaks.copy()
        collapsed[1, 1] = collapsed[0, 1] + 3
        self.assertEqual(gs.select(self.size[::-1], collapsed, weak), [])

    def test_cut_off_at_frame(self):
        peak = np.array([[4.45, 60.0, 44.0, 16.0, 1.0, 2.0, 1.45]])
        vote = np.array([[0.6, 3.2, 2.32, 0.0]])
        g = np.zeros((100, 120), "u1")
        g[36:52, 52:68] = 180
        pole = g.copy()
        pole[52:, 52:68] = 180
        self.assertFalse(gs.select(g.shape, peak, vote, gray=pole))
        g[52:, 44:76] = 180
        for gray in (g, 255 - g):
            ((_score, parts, details),) = gs.select(g.shape, peak, vote, gray=gray)
            self.assertTrue(details["clipped_flank"])
            self.assertEqual(parts[0][1][:, 1].max(), 1.0)
        self.assertAlmostEqual(vote[0, 1], 3.2)

    def test_evidence(self):
        image = np.full((112, 160, 3), 144, "u1")
        self.assertEqual(gs.detect(image), [])
        self.assertEqual(gs.detect(image[:8]), [])
        image[22:58, 62:77] = 29
        views = gs.describe(gs.luminance(image), self.peaks)
        separate = np.vstack(
            [gs.describe(gs.luminance(image), p[None, :]) for p in self.peaks]
        )
        np.testing.assert_allclose(views, separate, atol=1e-5)
        scores = gs.scores(views)
        self.assertEqual(scores.shape, (2, 4))
        np.testing.assert_allclose(scores[:, 2], gs.BODY_WIDTH)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(gs.select(self.size[::-1], self.peaks, self.scores - 20), [])


if __name__ == "__main__":
    unittest.main()
