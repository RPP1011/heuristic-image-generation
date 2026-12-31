import unittest

import numpy as np

from .motion import HIDDEN, trace
from .temporal import energy
from .train import pool


class Persistence(unittest.TestCase):
    def test_no_hidden_access(self):
        frames = {
            i: np.zeros((128, 128, 3), dtype=np.uint8)
            for i in range(3, 23)
            if i not in HIDDEN
        }
        p = np.array([[9.0, 4.0], [32.0, 88.0]])
        predictions = dict(trace(frames, p, np.ones(6)))
        self.assertEqual(tuple(predictions), HIDDEN)
        for v in predictions.values():
            np.testing.assert_allclose(v["local"], p)

    def test_energy_scope(self):
        np.testing.assert_allclose(energy().sum((1, 2)), 1)

    def test_minimum_pool(self):
        rng = np.random.default_rng(8)
        f = rng.integers(32, size=(12, 32, 32, 3), dtype=np.uint8)
        _, g = pool(f, np.arange(12), rng.integers(32, size=(12, 2)), rng, False)
        self.assertEqual(len(np.unique(g)), 12)
