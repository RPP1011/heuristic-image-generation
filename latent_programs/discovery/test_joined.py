"""The batched joined-cell operation is an implementation of paint()."""

import unittest

import numpy as np

from .geometry import body, component, edit, raster, scene


class JoinedTest(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(309)
        nodes = [
            component(
                i % 64,
                *rng.integers(-22, 23, 2),
                4,
                4,
                0,
                rng.integers(0, 32, 3),
                rng.integers(-31, 32, 3),
                i % 32,
            )
            for i in range(89)
        ]
        g = body(12, 28, nodes)
        g["join"] = True
        return scene([g], 64)

    def check_paths(self, z):
        np.testing.assert_array_equal(raster(z), raster(z, batch=False))

    def test_joined(self):
        z = self.fixture()
        for angle, scale in [(0, 100), (-19, 211), (111, 44), (98, 15), (8, 300)]:
            self.check_paths(
                edit(z, "parent", 0, 0, width=scale, height=scale, angle=angle)
            )
        self.check_paths(edit(z, "one", 0, 3, x=0, y=0, opacity=31))
        self.check_paths(edit(z, "one", 0, 2, width=10, angle=40))
        self.check_paths(edit(z, "one", 0, 4, warp=[[0, 0], [5, 8], [7, 5], [1, 3]]))
        self.check_paths(edit(z, "type", 0, 0, tint=[-1, 2, 5]))
        self.check_paths(edit(z, "parent", 0, 0, x=1000))

    def test_invalid(self):
        z = self.fixture()
        for kw in (
            {"opacity": 32},
            {"type": -1},
            {"rgb": [1, -1, 2]},
            {"gain": [2, 3, 99]},
            {"x": 5000},
        ):
            with self.assertRaises(ValueError):
                raster(edit(z, "one", 0, 47, **kw))
