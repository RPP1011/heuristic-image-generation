import json
import unittest
from pathlib import Path

import numpy as np

from .pilot import GEOM, TEXTURE, ade, apply, conditional, features, pixels, tree


class DirectLabels(unittest.TestCase):
    def test_zero_parent_and_child_geometry(self):
        rows = [
            (0, "chair", None, [0, 9, 9, 0], [0, 0, 9, 9]),
            (1, "leg", 0, [0, 1, 1, 0], [6, 6, 9, 9]),
        ]
        ((parent, name, x),) = ade(rows, 10, 10)
        self.assertEqual(name, "leg")
        self.assertEqual(parent, "chair")
        np.testing.assert_allclose(x, [0.2, 0.4, 1, 0.1, 0.8])
        im = np.arange(100, dtype="u1").reshape(10, 10)
        a, labels = pixels(im, rows, 10, 10)
        self.assertEqual(list(labels), ["chair"])
        self.assertTrue(labels["chair"].all())
        np.testing.assert_array_equal(a, pixels(im, [], 10, 10)[0])

    def test_manual_geometry_and_replay(self):
        upper = [0.5, 0.2, 1, 0.5, 0.1]
        lower = [0.5, 0.2, 1, 0.5, 0.9]
        r = tree([upper, lower], ["top", "base"], GEOM, 1)
        self.assertEqual(json.loads(json.dumps(r)), ["center_y", r[1], "top", "base"])
        self.assertEqual(apply(r, GEOM, [lower, upper]).tolist(), ["base", "top"])
        counts, _ = conditional([("chair", "leg", lower)], [("table", "leg", lower)])
        self.assertEqual(counts["test"], 1)
        self.assertEqual(counts["parent_spatial"], 0)

    def test_release_masks(self):
        rules = json.loads(Path(__file__).with_name("rules.json").read_bytes())
        x = features(np.zeros((32, 48), "u1")).reshape(-1, len(TEXTURE))
        for rule in rules["masks"].values():
            self.assertEqual(apply(rule, TEXTURE, x).dtype, np.dtype(bool))
