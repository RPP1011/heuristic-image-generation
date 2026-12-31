import json
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from continuum.grid import reduce
from planning.data import split_ids, train_masks
from planning.model import Planner
from planning.trace import trace


class PlannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Planner()
        cls.prompt = "A horse standing in a grassy field"
        cls.g, cls.p, cls.r = cls.m.generate(cls.prompt, 2, inspect=True)

    def test_grounded_trace(self):
        for x, y in [(64, 64), (0, 0), (127, 127), (53, 94)]:
            audit = trace(self.m, self.g, self.p, self.r, x, y)
            json.dumps(audit, allow_nan=False)
            info = audit["layout"]
            self.assertAlmostEqual(
                info["log_prior_odds"] + sum(info["terms"].values()),
                np.log(info["p"] / info["other_p"]),
                places=5,
            )
            for e in audit["splits"]:
                self.assertAlmostEqual(
                    sum(e["scores"].values()), e["log_odds"], places=6
                )
                self.assertTrue(e["interval"][0] <= e["draw"] < e["interval"][1])
                self.assertEqual(
                    e["choice"]["id"],
                    self.p["splits"][str(e["level"])][e["row"]][e["col"]],
                )
                self.assertNotEqual(e["alternative"]["id"], e["choice"]["id"])

    def test_preview_vs_override(self):
        e = self.m.explain(self.p, self.r, 8, 4, 4)
        k = e["alternative"]["id"]
        p = deepcopy(self.p)
        p["splits"]["8"][4][4] = k
        fixed = self.m.replay(p)
        diff = (fixed != self.g).any(-1)
        self.assertTrue(diff.any())
        diff[16:20, 16:20] = False
        self.assertFalse(diff.any())
        _, roll, _ = self.m.generate(self.prompt, 2, force={(8, 4, 4): k})
        self.assertEqual(roll["splits"]["8"][4][4], k)
        y, x = np.indices((8, 8))
        same = (y + x <= 8) & ~((y == 4) & (x == 4))
        np.testing.assert_array_equal(
            np.array(roll["splits"]["8"])[same], np.array(p["splits"]["8"])[same]
        )
        with self.assertRaises(ValueError):
            self.m.generate(self.prompt, 2, force={(8, 4, 4): 128})

    def test_old_collision_and_binding_limit(self):
        other = "A giraffe beside an elephant in a field"
        b, prog, _ = self.m.generate(other, 2)
        self.assertEqual(prog["layout"], self.p["layout"])
        self.assertTrue((self.g != b).any())
        a = self.m.generate(other, 2, mute=["intent"])[0]
        c = self.m.generate(self.prompt, 2, mute=["intent"])[0]
        np.testing.assert_array_equal(a, c)
        a = self.m.generate("blue vase beside red cup", 2)[0]
        b = self.m.generate("red vase beside blue cup", 2)[0]
        np.testing.assert_array_equal(a, b)

    def test_split_identity_and_partition(self):
        rng = np.random.default_rng(281)
        a = rng.normal(size=(8, 16, 16, 3)).astype("f")
        centers = self.m.trees[8]["centers"]
        codes = split_ids(a, reduce(a), centers)
        target = (a[0, 6:8, 12:14] - reduce(a)[0, 3, 6]).reshape(-1)
        self.assertEqual(codes[0, 3, 6], ((centers - target) ** 2).sum(1).argmin())
        sets = train_masks(np.arange(20000))
        np.testing.assert_array_equal(np.sum(sets, axis=0), 1)
        self.assertTrue(all(s.any() for s in sets))

    def test_published_eval(self):
        stats = json.loads(Path("run/plan_eval.json").read_text())
        with np.load("run/plan_scores.npz") as f:
            self.assertEqual(len(np.unique(f["ids"])), stats["test"])
            for n, v in stats["levels"].items():
                for key, target in v["bits"].items():
                    self.assertAlmostEqual(
                        f[key + "_" + n].mean(dtype=float), target, places=6
                    )
