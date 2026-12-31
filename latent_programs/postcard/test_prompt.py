"""Check the supplied text, the sampled placement and the rendered effect separately."""

import unittest

import numpy as np

from tabby.program import signal, visibility

from .generate import build
from .plan import parse, plan

LUMEN = "A vintage travel poster titled 'Cape Lumen' at sunset, with a red-striped lighthouse on the right, a sailboat on the left, and three gulls."
BAY = "A moonlit travel poster titled 'Starling Bay' with a cottage on the left, two sailboats on the right and no gulls."


def visible_x(p):
    owners = visibility(p, size=128)
    x = {}
    for i, obj in enumerate(p["surfaces"].values(), 1):
        cols = np.where(owners == i)[1]
        if len(cols):
            x.setdefault(obj["parent"], []).extend([cols.min(), cols.max()])
    return x


class PromptTests(unittest.TestCase):
    def test_extraction(self):
        self.assertEqual(
            parse(LUMEN),
            (
                {
                    "title": "Cape Lumen",
                    "time": "sunset",
                    "landmark": "lighthouse",
                    "landmark_color": "red",
                    "landmark_side": "right",
                    "boats": 1,
                    "boats_side": "left",
                    "gulls": 3,
                },
                [],
            ),
        )
        facts, remainder = parse(
            "A poster titled 'Night Lighthouse' with a cottage and a dragon"
        )
        self.assertEqual(facts, {"title": "Night Lighthouse", "landmark": "cottage"})
        self.assertEqual(remainder, ["dragon"])

    def test_boundaries(self):
        for bad in [
            "Three cars",
            "Four boats",
            "A lighthouse and a cottage",
            "A lighthouse at noon and sunset",
            "A lighthouse on the left with a sailboat on the left",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan(bad, 2)

    def test_multiple_interpretations(self):
        fixed = plan(LUMEN, 2)
        self.assertEqual(build(fixed), build(plan(LUMEN, 2)))
        other = plan(LUMEN, 24)
        self.assertEqual(fixed["explicit"], other["explicit"])
        self.assertNotEqual(fixed["geometry"], other["geometry"])
        for seed in (0, 1, 2, 3, 17, 24, 68, 345):
            with self.subTest(seed=seed):
                p = build(plan(LUMEN, seed))
                x = visible_x(p)
                self.assertEqual(
                    p["surfaces"]["heading_title"]["text"]["value"], "CAPE LUMEN"
                )
                self.assertGreater(min(x["lighthouse"]), 128)
                self.assertLess(max(x["boat_1"]), 128)
                self.assertIn("sun", x)
                self.assertEqual(sum(k.startswith("gull_") for k in x), 3)
                self.assertEqual(sum(k.startswith("boat_") for k in x), 1)

    def test_night(self):
        x = visible_x(build(plan(BAY, 2)))
        self.assertIn("moon", x)
        self.assertNotIn("lighthouse", x)
        self.assertLess(max(x["cottage"]), 128)
        self.assertGreater(min(x["boat_1"] + x["boat_2"]), 128)
        self.assertFalse(any(k.startswith("gull_") for k in x))

    def test_repaint(self):
        a = build(plan(LUMEN, 2))
        b = build(plan(LUMEN.replace("red-striped", "blue-striped"), 2))
        self.assertEqual(a["groups"], b["groups"])
        np.testing.assert_array_equal(visibility(a), visibility(b))
        changed = [
            i
            for i, (k, v) in enumerate(a["surfaces"].items(), 1)
            if b["surfaces"][k] != v
        ]
        self.assertEqual(len(changed), 6)
        changed_samples = np.isin(visibility(a), changed)
        allowed = changed_samples.reshape(256, 2, 256, 2).any((1, 3))
        actual = (signal(a) != signal(b)).any(2)
        self.assertTrue(actual.any())
        self.assertFalse(actual[~allowed].any())


if __name__ == "__main__":
    unittest.main()
