"""Controls for boundary projection, repeated evidence and unseen arguments."""

import unittest

import numpy as np

from . import grammar_segments as gs


class GrammarTests(unittest.TestCase):
    def test_intersection_and_ambiguity(self):
        key = (1, 1, 3, 2, 0)
        rows = [(i, key, ("inside", "outside"), "outside") for i in range(3)]
        self.assertEqual(gs.learn(rows), (gs.Production(key, 1, 3),))
        self.assertFalse(gs.learn([rows[0]] * 5))
        self.assertFalse(gs.learn([(i, key, (1, 1), 1) for i in range(3)]))
        rows.append((4, key, (4, 5), 4))
        self.assertFalse(gs.learn(rows))
        self.assertEqual(gs.learn(rows, fraction=0.7), (gs.Production(key, 1, 3),))
        self.assertFalse(gs.learn(rows + [rows[-1]] * 20, fraction=0.8))

    def test_apply_on_new_boundaries(self):
        photos = []
        for offset in (0, 4, 8):
            frame = np.zeros((70, 96), "u1")
            frame[10:50, 12 + offset : 62 + offset] = 180
            poly = np.array([[12, 10], [62, 10], [62, 50], [12, 50]]) + [offset, 0]
            photos.append((frame, [poly]))
        grammar = gs.learn(gs.demonstrations(photos))
        image = np.full((80, 80), 200, "u1")
        image[20:60, 20:60] = 20
        true = np.array([[20, 20], [60, 20], [60, 60], [20, 60]])
        prior = true + [-3, 0]
        adjusted, trace = gs.refine(image, prior, grammar)
        self.assertTrue(any(actions for _, _, actions in trace))
        self.assertLess(np.linalg.norm(adjusted - true), np.linalg.norm(prior - true))
        for g, obs in [(grammar, np.zeros_like(image)), ((), image)]:
            np.testing.assert_array_equal(gs.refine(obs, prior, g)[0], prior)
        np.testing.assert_array_equal(prior, true + [-3, 0])
