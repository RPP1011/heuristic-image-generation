"""Run with python -m unittest planning.steer_test."""

import unittest

import numpy as np

from planning.model import Planner
from planning.steer import field, generate, tilt
from planning.steer_run import plural


class SteeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Planner()

    def test_budget_and_unknown(self):
        p = np.array([[0.1, 0.8, 0.1], [0.4, 0.4, 0.2]])
        d = np.array([[2, 0.0, -1], [0.0, 0.0, 0.0]])
        q, gain, kl = tilt(p, d)
        np.testing.assert_allclose(q.sum(1), 1)
        np.testing.assert_allclose(q[1], p[1])
        self.assertTrue(np.all(kl <= 0.12))
        self.assertTrue(np.all(gain <= 6))
        self.assertGreater(q[0, 0], p[0, 0])
        self.assertGreater(kl[0], 0.118)
        for a in field(self.model.w["intent"], "zzzzzxxqqzz").values():
            np.testing.assert_array_equal(a, 0)
        with self.assertRaises(ValueError):
            tilt(p, d, -1)

    def test_position_only_cannot_distinguish_equal_energy_bands(self):
        w = self.model.w["intent"]
        directions = field(w, "a giraffe", spatial=True)
        for n, d in directions.items():
            size = n // 8
            cells = d.reshape(8, size, 8, size, 128)
            np.testing.assert_allclose(cells.mean((0, 2)), 0, atol=1.0e-6)
            band = w[f"band{n}"]
            for label in np.unique(band):
                np.testing.assert_allclose(
                    np.ptp(d[:, :, band == label], axis=2), 0, atol=1.0e-6
                )

    def test_same_draws_and_replay(self):
        grid, _, _ = self.model.generate("a horse", 1, layout=32)
        off, _ = generate(self.model, "a horse", 1, layout=32, budget=0.0)
        np.testing.assert_array_equal(grid, off)
        new, p = generate(self.model, "a horse", 1, layout=32)
        np.testing.assert_array_equal(self.model.replay(p), new)
        self.assertEqual(len(p["steering"]["changes"]), 320)
        self.assertTrue(np.any(grid != new))

    def test_unordered_tile_expectation(self):
        rng = np.random.default_rng(53)
        grid = rng.integers(0, 32, size=(32, 32, 5), dtype="uint8")
        tiles = (
            grid.reshape(8, 4, 8, 4, 5).transpose(0, 2, 1, 3, 4).reshape(64, 4, 4, 5)
        )
        values = []
        for i in range(64):
            shifted = (
                np.roll(tiles, i, axis=0)
                .reshape(8, 8, 4, 4, 5)
                .transpose(0, 2, 1, 3, 4)
                .reshape(32, 32, 5)
            )
            full, average = plural(self.model, shifted, ("giraffe", "horse"))
            values.append(full)
        np.testing.assert_allclose(np.mean(values, axis=0), average, atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
