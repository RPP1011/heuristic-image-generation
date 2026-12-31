import json
import unittest
from pathlib import Path

import numpy as np

from actions.context import CONTEXT, fold, predict, weights
from actions.fit import INDEX
from actions.model import ActionModel, pair_layout
from actions.rules import features, learn, locate
from codec import heldout


class RuleTests(unittest.TestCase):
    def test_anchor_recovery(self):
        xs = np.linspace(-0.4, 0.4, 25)
        rows = [
            {
                "center": np.array([x + 0.1, 0.2]),
                "features": {"wrists": [x, 0]},
                "scale": 0.3,
            }
            for x in xs
        ]
        rule = learn(rows)
        self.assertEqual((rule["anchor"], rule["gain"]), ("wrists", 1))
        np.testing.assert_allclose(locate(rule, {"wrists": [-0.3, 0]}), [-0.2, 0.2])
        np.testing.assert_allclose(locate(rule, {}), [0.1, 0.2])
        self.assertEqual(learn(rows[:3])["anchor"], "box")

    def test_no_target_in_landmark_features(self):
        p = np.zeros((17, 3))
        p[[9, 10]] = [[0.2, 0.4, 2], [1, 0.8, 1]]
        f = features(p, 0.5)
        np.testing.assert_allclose(f["wrists"], [0.05, 0.1])
        np.testing.assert_allclose(f["higher wrists"], [-0.15, -0.1])
        self.assertNotIn("hips", f)

    def test_framing(self):
        for center in ([0.5, 0.5], [-3.0, 2.0], [0.0, 0.0]):
            xy, wh = pair_layout([0.5, 1.7], center, 1.4)
            xy, wh = map(np.array, (xy, wh))
            self.assertTrue(np.all(xy - wh / 2 >= 0))
            self.assertTrue(np.all(xy + wh / 2 <= 1))
            np.testing.assert_allclose((xy[1] - xy[0]) / max(wh[0]), center)
            self.assertAlmostEqual(max(wh[1]) / max(wh[0]), 1.4)

    def test_role_fold(self):
        r = {"action": "cut", "object": "paper", "role": "obj"}
        self.assertEqual(fold(r), fold({**r, "role": "instr", "actor": 22}))

    def test_weight_trace(self):
        index = json.loads((Path(__file__).resolve().parents[1] / CONTEXT).read_text())
        for verb, noun in (
            ("throw/obj", "sports ball"),
            ("throw/obj", "no noun"),
            ("unknown", "unknown"),
        ):
            w = weights(index, verb, noun)
            self.assertAlmostEqual(sum(w.values()), 1.0)
            xy, s, parts = predict(index, verb, noun, {"outer wrists": [-0.3, 0.45]})
            replay = sum(
                p["weight"] * (np.array(p["landmark"]) * p["gain"] + p["offset"])
                for p in parts
            )
            np.testing.assert_allclose(xy, replay)
            self.assertGreater(s, 0)

    def test_training_ids(self):
        index = json.loads((Path(__file__).resolve().parents[1] / INDEX).read_text())
        for r in index["library"].values():
            self.assertFalse(heldout(r["image"]))
            self.assertIn(r["license"], [4, 7, 9, 10])

    @unittest.skipUnless(
        Path("cache/actions/actors.npz").exists()
        and Path("cache/regions/bank.npz").exists(),
        "needs private appearance caches",
    )
    def test_fixed_identity(self):
        model = ActionModel()
        a = model.compile("a person throwing a ball", 1)
        b = model.retarget(a, "kick")
        ids = lambda p: {layer["slot"]: layer["annotation"] for layer in p["layers"]}
        self.assertEqual(ids(a), ids(b))
        self.assertNotEqual(
            a["placement"]["relative_center"], b["placement"]["relative_center"]
        )
        self.assertNotEqual(a["layers"][0]["image"], a["layers"][1]["image"])
        self.assertEqual(
            model.render(b).tobytes(), model.render(json.loads(json.dumps(b))).tobytes()
        )
