import unittest

import numpy as np

from .concept_graph import ImageGraph, replay_edit
from .editor import Edit, render


class ImageTest(unittest.TestCase):
    def test_reuse(self):
        rgb = np.full((128, 128, 3), 96, np.uint8)
        e = Edit.encode(rgb)
        grid = e.base.decode()
        g = ImageGraph(grid, e.base.children)
        np.testing.assert_array_equal(g.grid(), grid)
        self.assertEqual(len(g.instances), 2047)
        repeated = g.describe()["repeated_composites"]
        key = max(repeated, key=repeated.get)
        path = next(p for p, v in g.instances.items() if v["type"] == key)
        delta = (2, 0, 0)
        one = g.grid(path=path, delta=delta)
        all_uses = g.grid(type_id=key, delta=delta)
        changed = np.any(one != grid, axis=-1)
        self.assertTrue(changed.any())
        self.assertEqual(
            np.sum(np.any(all_uses != grid, axis=-1)), changed.sum() * repeated[key]
        )
        np.testing.assert_array_equal(one[changed], all_uses[changed])
        for shared, expected in [(False, one), (True, all_uses)]:
            state = {
                "selection": g.instances[path]["node"],
                "shared": shared,
                "tint_rgb5": delta,
            }
            np.testing.assert_array_equal(
                replay_edit(g, state), render(expected, g.book)
            )
