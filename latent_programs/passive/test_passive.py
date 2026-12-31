"""Offline tests of registration, membership, replay and visibility."""

import unittest
from itertools import combinations

import numpy as np

from tree.evaluate import project

from .audit import query_scores
from .evaluate import clicks
from .learn import encode, loss, merge, neighbors, tiles
from .program import apply
from .replay import paint
from .select import matched, region
from .visibility import margin, metrics, truth


class PassiveTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(888).uniform(-0.02, 0.02, (60, 3))
        self.x[30:, 0] += 0.11
        self.y = self.x.copy()
        self.y[30:, 1] += 0.1
        self.tr = np.stack([self.x, self.y])

    def test_translation(self):
        self.assertAlmostEqual(loss(self.tr, np.arange(30, 60), "rigid"), 0)
        self.assertGreater(loss(self.tr, np.arange(60), "rigid"), 0)

    def test_rotation(self):
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        tr = np.stack([self.x, self.x @ r])
        labels = np.zeros(len(self.x), int)
        codes = encode(tr, labels)
        np.testing.assert_allclose(apply(tr[1], labels, codes, 1), self.x, atol=1e-9)
        self.assertAlmostEqual(loss(tr, np.arange(60), "rigid"), 0)
        self.assertGreater(loss(tr, np.arange(60), "offset"), 0.001)

    def test_no_reflection(self):
        mirror = self.x * [-1, 1, 1]
        self.assertGreater(
            loss(np.stack([self.x, mirror]), np.arange(60), "rigid"), 1e-4
        )

    def test_persistent_identity(self):
        initial = tiles(self.x, 7)
        graph = neighbors(self.x, initial)
        labels, log, roots = merge(self.tr, initial, graph, threshold=0.001)
        self.assertEqual(len(roots), 2)
        self.assertEqual(len(log), 5)
        self.assertTrue(np.all(labels[:30] == labels[0]))
        self.assertTrue(np.all(labels[30:] != labels[0]))
        pred = apply(self.y, labels, encode(self.tr, labels), 1)
        np.testing.assert_allclose(pred, self.x, atol=1e-8)
        fixed, _, _ = merge(self.tr, initial, graph, "space", count=2)
        self.assertEqual(len(set(fixed)), 2)

    def test_probe(self):
        active, _ = region(self.tr, 0)
        self.assertEqual(active.sum(), 30)
        self.assertTrue(active[0])
        self.assertEqual(matched(self.x, 0, 30).sum(), 30)

    def test_ownership(self):
        links = np.repeat([0, 1, 2], 20)
        matrices = np.tile(np.eye(4), (2, 3, 1, 1))
        matrices[1, 1:, 0, 3] = 0.1
        qs = clicks(self.x, links, matrices, np.ones(60, bool))
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0][1].tolist(), [False, True, True])

    def test_oracle(self):
        labels = np.arange(60) % 6
        target = (labels < 2) | ((labels == 2) & (np.arange(60) < 10))
        scores = query_scores(labels, target, 0)
        best = 0
        for k in range(1, 7):
            for ids in combinations(range(6), k):
                a = np.isin(labels, ids)
                best = max(best, (a & target).sum() / (a | target).sum())
        self.assertAlmostEqual(best, scores["best_union"])

    def test_color_is_local(self):
        original = np.zeros((4, 3), np.uint8)
        selection = np.arange(4) == 1
        result = paint((original,), selection, [255, 0, 0])[-1]
        self.assertEqual(result[1].tolist(), [124, 0, 0])
        self.assertFalse(result[~selection].any())
        self.assertFalse(original.any())

    def test_occlusion(self):
        cam = project(np.eye(4), 120)
        points = np.array([[0, 0, -1], [0, 0, -1.1]])
        np.testing.assert_allclose(margin(points, cam), [0, 0.1])
        a, b = truth(
            points,
            np.array([0, 1]),
            cam,
            np.full((128, 128), 1000),
            np.zeros((128, 128)),
        )
        self.assertEqual(a.tolist(), [True, False])
        self.assertEqual(b.tolist(), [False, True])
        self.assertEqual(metrics(b, margin(points, cam))["auc"], 1)
        self.assertEqual(metrics(b, np.zeros(2))["auc"], 0.5)
