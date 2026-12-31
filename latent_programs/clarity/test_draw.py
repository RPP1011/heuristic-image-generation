import unittest
from collections import Counter

import numpy as np

from clarity.draw import Isolated, scenes
from regions.model import RegionModel


class TestDraw(unittest.TestCase):
    def test_schedule(self):
        labels = ["kite", "dog", "tennis racket", "toothbrush"]
        draws = list(scenes(labels))
        self.assertEqual(draws, list(scenes(labels[::-1])))
        self.assertEqual(
            Counter(s[0] for s in draws),
            dict.fromkeys(["single", "mixed", "repeat", "tinted"], 4),
        )
        self.assertEqual(
            Counter(name for *_, ns in draws for name in ns), dict.fromkeys(labels, 8)
        )
        for g, _, _, ns in draws:
            if g in {"tinted", "mixed"}:
                self.assertNotEqual(ns[0], ns[1])

    def test_original_codes(self):
        m = Isolated.__new__(Isolated)
        m.atlas = "original"
        m.surface = False
        rng = np.random.default_rng(1234)
        m.book = rng.normal(size=(256, 16)).astype("f")
        grid = rng.integers(32, size=(6, 7, 5), dtype=np.uint8)
        grid[..., 4] %= 16
        m.bank = {"c1": grid, "m1": np.packbits(rng.integers(2, size=(24, 28)))}
        m.classes = {"kite": [{"annotation": 1, "mass": 1, "quality": 1}]}
        for request in ("kite", "blue kite", "3 red kite"):
            program = m.compile(request, 33)
            for layer in program["layers"]:
                baseline = RegionModel.decode_layer(m, layer)
                self.assertEqual(baseline.tobytes(), m.decode_layer(layer).tobytes())
                layer["tint"] = "surface"
                self.assertEqual(m.tint_error(layer) is not None, bool(layer["color"]))
                code, _ = m.codes(layer)
                np.testing.assert_array_equal(code[..., 3:], grid[..., 3:])
