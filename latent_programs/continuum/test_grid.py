import json
import unittest
from pathlib import Path

import numpy as np

from continuum.generate import Canvas
from continuum.grid import expand, features, reduce


class GridTests(unittest.TestCase):
    def test_no_future_lookahead(self):
        rng = np.random.default_rng(52)
        parent = rng.uniform(0, 31, (16, 4, 4, 3))
        children = rng.uniform(0, 31, (16, 8, 8, 3))
        y, x = divmod(np.arange(16), 4)
        seen = features(parent, children, y, x)
        for i in range(16):
            row, col = np.indices((8, 8))
            children[i, row // 2 + col // 2 >= y[i] + x[i]] = 32
        np.testing.assert_array_equal(seen, features(parent, children, y, x))

    def test_local_split(self):
        gen = Canvas()
        w = gen.trees[8]
        a = np.ones((8, 8, 3), np.float32) * 15
        codes = np.full((8, 8), np.argmin(abs(w["centers"]).sum(1)), int)
        value, _ = expand(a, w, np.random.default_rng(3), codes)
        np.testing.assert_allclose(reduce(value[None])[0], a, atol=0.001)
        codes[3, 4] = abs(w["centers"]).sum(1).argmax()
        changed, _ = expand(a, w, np.random.default_rng(4), codes)
        delta = (value != changed).any(-1)
        self.assertTrue(delta.any())
        delta[6:8, 8:10] = False
        self.assertFalse(delta.any())

    def test_replay(self):
        gen = Canvas()
        rows = Path("run/continuum_draws.jsonl").read_text().splitlines()
        for line in rows:
            p = json.loads(line)["program"]
            decoded = gen.replay(p)
            self.assertEqual(decoded.shape, (32, 32, 5))
            self.assertLess(decoded[..., 4].max(), 16)
        p["splits"]["8"][0][0] = 128
        with self.assertRaises(ValueError):
            gen.replay(p)
