import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from .corpus import OUT
from .generate import plan, vocabulary
from .geometry import corners, decode, edit, examples, written
from .review import SET, correct, tally, tasks
from .spatial import fit


class Geometry(unittest.TestCase):
    def test_manual_scope(self):
        views = examples()
        initial = decode(views["original"])
        for name, z in views.items():
            replay = json.loads(json.dumps(z))
            im = decode(replay)
            change = np.any(im != initial, 2).reshape(2, 96, 2, 96).any((1, 3))
            expected = np.zeros((2, 2), bool)
            if name.startswith("shared"):
                expected[0] = True
            elif name == "parent":
                expected[:, 0] = True
            elif name != "original":
                expected[0, 0] = True
            np.testing.assert_array_equal(change, expected)

    def test_encoder_free(self):
        z = written()
        with patch("discovery.generate.vocabulary", side_effect=AssertionError):
            result = decode(z)
        self.assertEqual(result.shape, (192, 192, 3))

    def test_transform(self):
        z = written()
        moved = edit(z, "parent", 0, 0, x=55, y=94)
        self.assertEqual(z["groups"][0]["x"], 50)
        for k in range(2):
            pts = []
            for src in [z, moved]:
                g = src["groups"][0]
                pts.append(corners(g, g["parts"][k], {}))
            np.testing.assert_allclose(pts[1] - pts[0], [[5, -2]] * 4, atol=0.0001)
        with self.assertRaises(ValueError):
            decode(edit(z, "one", 0, 0, warp=[[100, 100], [0, 0], [0, 0], [0, 0]]))
        with self.assertRaises(ValueError):
            edit(z, "parent", 0, 0, type=3)


class Language(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(len(tasks()), 520)
        pairs = SET["pairs"]
        self.assertEqual(len({(a, b) for a, _, b, _ in pairs}), 100)
        for key in ("above", "below", "left of", "right of"):
            self.assertEqual(sum(r == key for _, r, _, _ in pairs), 50)
        examples = [k for batch in SET["lessons"].values() for k in batch]
        self.assertEqual(len(set(examples)), 128)
        self.assertFalse(set(examples) & set(SET["train"]))

    def test_fit(self):
        params = fit(json.loads((OUT / "gestures.json").read_text()))
        self.assertEqual(params, json.loads((OUT / "spatial.json").read_text()))

    def test_planner(self):
        self.assertFalse(set(SET["lessons"]) & set(vocabulary(False)))
        for w in SET["lessons"]:
            self.assertIn(w, vocabulary())
        a = plan("boat", 7)
        self.assertEqual(a, plan("boat", 7, lessons=False))
        self.assertNotEqual(a, plan("boat", 1))
        with self.assertRaises(ValueError):
            plan("unknowntoken")
        with self.assertRaises(ValueError):
            plan("cat unknowntoken boat")
        for word in ("boat", "cat"):
            with patch("discovery.generate.vocabulary", wraps=vocabulary):
                self.assertNotEqual(
                    plan(word + " left of car"), plan(word + " right of car")
                )

    def test_judgment(self):
        self.assertTrue(correct(["cat"], ["a kitten"]))
        self.assertFalse(correct(["cat"], None))
        self.assertFalse(correct(["cat"], ["dog or cat"]))
        self.assertTrue(correct(["cat", "above", "dog"], ["puppy", "below", "cat"]))
        self.assertFalse(correct(["cat", "above", "dog"], ["puppy", "above", "cat"]))
        # Synthetic inputs test scoring only. Never write these to disk.
        ballots = [
            {
                "deck": "fixture",
                "participant": str(i),
                "answers": {k: None for k in tasks()},
            }
            for i in range(3)
        ]
        self.assertFalse(tally(ballots, "fixture")["naming_thresholds"])
        with self.assertRaises(ValueError):
            tally([ballots[0]] * 3, "fixture")
        with self.assertRaises(ValueError):
            tally(ballots[:2], "fixture")
        modified = deepcopy(ballots)
        modified[0]["answers"].pop("p000")
        with self.assertRaises(ValueError):
            tally(modified, "fixture")


if __name__ == "__main__":
    unittest.main()
