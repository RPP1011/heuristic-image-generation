"""Controls on interrupted edges, repeated silhouettes and merge behavior."""

import unittest

import cv2 as cv
import numpy as np

from . import branch_detector, branch_probe, bridge_regions, scene_checks, sortie_shape


class BridgeTests(unittest.TestCase):
    def test_uses_remaining_border(self):
        g = np.zeros((96, 128), "u1")
        cv.rectangle(g, (27, 24), (79, 59), 190, 2)
        g[19:28, 45:65] = 0
        q = bridge_regions.search(g, 80)
        self.assertEqual(len(q), 80)

        # The proposal grid is coarse. Test the actual localization criterion
        # and compare with the same grid after erasing the entire border.
        def best(rects):
            overlap = np.maximum(
                0,
                np.minimum(rects[:, 2:], [80, 60]) - np.maximum(rects[:, :2], [27, 24]),
            ).prod(1)
            area = (rects[:, 2:] - rects[:, :2]).prod(1)
            return np.max(overlap / (area + 53 * 36 - overlap))

        self.assertGreaterEqual(best(q[:10]), 0.50)
        self.assertLess(best(bridge_regions.search(np.zeros_like(g), 80)), 0.50)
        self.assertTrue((q[:, :2] >= 0).all() and (q[:, 2:] <= g.shape[::-1]).all())
        self.assertEqual(len(np.unique(q, axis=0)), len(q))
        other = bridge_regions.search(g[:, ::-1], 80)
        self.assertFalse(np.array_equal(q, other))
        np.testing.assert_array_equal(
            bridge_regions.search(g, 80, control=True),
            bridge_regions.search(g[:, ::-1], 80, control=True),
        )

    def test_empty(self):
        g = np.zeros((3, 4), "u1")
        self.assertEqual(bridge_regions.search(g, 100).shape, (0, 4))
        with self.assertRaises(ValueError):
            bridge_regions.search(g, -1)
        with self.assertRaises(ValueError):
            branch_detector.programs("nope")

    def test_bank_choice_and_paths(self):
        g = np.random.default_rng(711).integers(0, 256, (96, 122), dtype="u1")
        first, x = branch_detector.regions(g)
        second, y = branch_detector.regions(g, search="bridge")
        self.assertEqual(len(first), len(second))
        self.assertEqual(x.shape, y.shape)
        keys = branch_detector.programs("bridge")["roles"]
        self.assertEqual(len(keys), 37)
        self.assertIn("sheep", keys)
        self.assertNotIn("sheep", branch_detector.programs()["roles"])
        for role in keys:
            v = branch_detector.score(role, y[:2], search="bridge")
            for j, row in enumerate(y[:2]):
                paths = branch_detector.explain(role, row, search="bridge")
                self.assertAlmostEqual(
                    float(v[j]), np.mean([t["vote"] for t in paths]), places=6
                )
        z, r = branch_probe.encode(
            g, "demo", search="bridge", balance=0.25, roles=["person", "suitcase"]
        )
        self.assertEqual(r["unsupported"], ["suitcase"])
        self.assertEqual(r["search"], "bridge")
        self.assertTrue(r["offers"])
        for k in z["structure"]["pieces"]:
            self.assertEqual(set(k), {"outline", "role", "form"})

    def test_partial_rim(self):
        q = np.array([[0.2, 0.2], [0.7, 0.2], [0.7, 0.6], [0.2, 0.6]])
        shape = np.array([100.0, 100.0])
        offers = [(0.8, [("dish", q), ("dish_rim", q * 0.45 + 0.13)], "arcs", {})]
        for role in ("plate", "bowl", "cup"):
            old = [({"role": role}, q * shape, "full rim")]
            self.assertIs(
                scene_checks.insert_repetitions(old, shape, [], [], offers), old
            )
        rows = [({"role": "banana"}, q * shape, "fruit")]
        new = scene_checks.insert_repetitions(rows, shape, [], [], offers)
        self.assertEqual([p["role"] for p, _, _ in new], ["dish", "dish_rim", "banana"])
        self.assertEqual(new[1][0]["parent"], 0)


class Silhouettes(unittest.TestCase):
    def test_separation(self):
        def item(x, y):
            return (
                None,
                np.array([x, y]),
                np.array([1.0, 0.0]),
                np.array([48, 24]),
                0.37,
                0.56,
            )

        self.assertFalse(sortie_shape.compatible(item(30, 20), item(65, 25)))
        self.assertTrue(sortie_shape.compatible(item(30, 20), item(65, 52)))

    def test_solo_and_peers(self):
        # A silhouette by itself cannot establish a formation.
        g = np.full((190, 260), 190, "u1")
        body = np.array(
            [
                [0, 20],
                [20, 15],
                [38, 0],
                [52, 0],
                [40, 16],
                [62, 15],
                [70, 7],
                [76, 7],
                [70, 20],
                [76, 33],
                [70, 33],
                [62, 25],
                [40, 24],
                [52, 40],
                [38, 40],
                [20, 25],
            ],
            "i4",
        )
        cv.fillPoly(g, [body + [20, 22]], 35)
        self.assertFalse(sortie_shape.detect(g))
        self.assertTrue(sortie_shape.detect(g, peers=False))
        cv.fillPoly(g, [body + [100, 95]], 35)
        self.assertEqual(len(sortie_shape.detect(g)), 2)
        self.assertFalse(sortie_shape.detect(np.random.default_rng(50).permutation(g)))
