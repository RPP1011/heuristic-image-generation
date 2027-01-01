"""Fast invariants for the two diagnostic paths."""

import unittest

import numpy as np

from codec import render
from confluence.code import book
from tabby.program import visibility

from .ceiling import nearest
from .portrait import make


class StudyTest(unittest.TestCase):
    def test_exact_when_representable(self):
        rng = np.random.default_rng(408)
        z = rng.integers([0, 0, 0, 0, 0], [32, 32, 32, 256, 16], size=(1, 3, 4, 5), dtype=np.uint8)
        z[0, 0, 0] = [0, 31, 8, 253, 15]
        target = render(z, book())[0].round().astype(np.uint8)
        best = nearest(target, batch=5)
        np.testing.assert_array_equal(render(best[None], book())[0].round(), target)

    def test_coverage_and_terms(self):
        p = make()
        self.assertEqual(p, make())
        ids = visibility(p, size=356)
        self.assertTrue(np.all(ids > 0))
        for obj in p["surfaces"].values():
            used = {"base"}
            if obj.get("tilt"):
                used.update(["across", "down"])
            if obj.get("rounded"):
                used.update(["twist", "bend_x", "bend_y"])
            if obj.get("shadow_from"):
                used.add("contact")
            used.update(obj.get("marks", {}))
            used.update(obj.get("light", {}))
            self.assertEqual(used, set(obj["tone"]))


if __name__ == "__main__":
    unittest.main()
