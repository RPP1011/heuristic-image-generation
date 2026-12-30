import json
import unittest

import numpy as np

from check_folds import folds
from discover_programs import RUN, induce, score
from program import Model
from rule_program import KEYS, SCALES, Generator, expand, learn_leaves, partitions


class TestRules(unittest.TestCase):
    def test_no_hidden_counts(self):
        fit, dev, hidden = partitions()
        with np.load(RUN / "groups.npz") as f:
            table = f["tables"][0]
        # Make the test rows wildly different and rerun the deterministic program search.
        changed = table.copy().reshape(-1, 16)
        changed[hidden] = np.arange(16) * 100_000_000
        gen = Generator()
        model, _ = induce(changed)
        self.assertEqual(json.loads(json.dumps(model)), gen.tree)
        learned = learn_leaves(changed, np.r_[fit, dev])
        for k, v in gen.leaves.items():
            np.testing.assert_allclose(learned[k], v, atol=1e-10)

    def test_emit_and_specialize(self):
        g = Generator()
        self.assertEqual(len(list(g.emit())), 4096)
        self.assertEqual(len(list(g.emit(A=6))), 256)
        self.assertEqual(len(list(g.emit(A=6, B=6))), 16)
        only = list(g.emit(A=6, B=6, C=9))
        self.assertEqual(len(only), 1)
        self.assertEqual(only[0][1].argmax(), 9)
        info = g.explain(6, 6, 9)
        self.assertTrue(info["masked"])
        np.testing.assert_allclose(only[0][1], info["distribution"])
        for bad in [{"X": 2}, {"A": -1}, {"C": 16}]:
            with self.assertRaises(ValueError):
                list(g.emit(**bad))

    def test_replay(self):
        report = json.loads((RUN / "generator.json").read_text())
        hidden = partitions()[2]
        with np.load(RUN / "generator_validation.npz") as val:
            for i, r in enumerate(SCALES):
                for depth in range(5):
                    g = Generator(r, depth)
                    p = expand(g.tree, g.leaves, KEYS[hidden])
                    self.assertTrue((p > 0).all())
                    np.testing.assert_allclose(p.sum(1), 1)
                    scores = score(val["counts"][i, hidden], p)
                    for k, v in scores.items():
                        self.assertAlmostEqual(
                            v,
                            report["scales"][i]["scores"]["hidden"][
                                "depth_" + str(depth)
                            ][k],
                        )

    def test_folds(self):
        keys = []
        for split in folds():
            self.assertEqual(len(set(np.concatenate(split))), 4096)
            keys.extend(split[-1])
        self.assertEqual(sorted(keys), list(range(4096)))

    def test_intervene(self):
        m = Model()
        code = m.generate("sky", 11)[0]
        code[..., 4] = 6
        for r in SCALES:
            g = Generator(r)
            out, rule = g.complete(code, 0, 0)
            changed = code.copy()
            changed[r, r, 3] ^= 255
            self.assertEqual(rule, g.complete(changed, 0, 0)[1])
            self.assertEqual(g.group[out[r, r, 3]], rule["prediction"])
            allowed = np.zeros_like(code, bool)
            allowed[r, r, 3] = True
            np.testing.assert_array_equal(code[~allowed], out[~allowed])
            with self.assertRaises(ValueError):
                g.complete(code, 31, 31)


if __name__ == "__main__":
    unittest.main()
