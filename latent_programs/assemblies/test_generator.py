"""Checks use only published weights and procedures, no photo or network access."""

import hashlib
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from .fit import fit
from .generate import decode, plan, weights, written
from .relations import ROOT, describe, dictionary


class Generation(unittest.TestCase):
    def test_reproduce_pod_fit(self):
        self.assertEqual(
            fit(json.loads((ROOT / "statistics.json").read_text())),
            json.loads((ROOT / "trained.json").read_text()),
        )

    def test_replay_and_unknown(self):
        z = plan("a bird above a train", 71, aligned=True, blend=True)
        replay = json.loads(json.dumps(z))
        self.assertEqual(z, plan("bird above train", 71, aligned=True, blend=True))
        self.assertNotEqual(z, plan("bird above train", 72, aligned=True, blend=True))
        with patch("assemblies.generate.weights", side_effect=AssertionError):
            np.testing.assert_array_equal(decode(replay), decode(z))
        for txt in ("", "foobarxyz", "car above", "dog and cat and elephant"):
            with self.assertRaises(ValueError):
                plan(txt)

    def test_manual(self):
        z = written()
        one = deepcopy(z)
        one["groups"][0]["nodes"][0][3] = 0
        both = deepcopy(z)
        both["shared"] = {"12": [-26, 5, 0]}
        base = decode(z)
        self.assertFalse(np.array_equal(decode(one)[:, :96], base[:, :96]))
        np.testing.assert_array_equal(decode(one)[:, 96:], base[:, 96:])
        self.assertFalse(np.array_equal(decode(both)[:, 96:], base[:, 96:]))
        np.testing.assert_array_equal(decode(both)[:, :96], decode(both)[:, 96:])

    def test_shared_scope_and_layout(self):
        for a, b, axis in [("left of", "right of", 1), ("above", "below", 0)]:
            u = plan("cat " + a + " dog")
            v = plan("cat " + b + " dog")
            w = plan("car " + a + " dog")
            np.testing.assert_array_equal(np.roll(decode(u), 96, axis=axis), decode(v))
            self.assertEqual(u["groups"][1], w["groups"][1])
            self.assertNotEqual(u["groups"][0], w["groups"][0])
            np.testing.assert_array_equal(
                np.split(decode(u), 2, axis=axis)[1],
                np.split(decode(w), 2, axis=axis)[1],
            )

    def test_hidden_neighbors_cannot_change_predictors(self):
        rng = np.random.default_rng(202)
        initial = rng.integers(32, size=(10, 32, 32, 3), dtype=np.uint8)
        alt = rng.integers(32, size=initial.shape, dtype=np.uint8)
        alt[:, 14:18, 14:18] = initial[:, 14:18, 14:18]
        args = (np.arange(10), np.full((10, 2), 16), dictionary())
        a, b = describe(initial, *args), describe(alt, *args)
        self.assertTrue((a[:, 0] != b[:, 0]).any())
        np.testing.assert_array_equal(a[:, 1:], b[:, 1:])

    def test_grammar(self):
        self.assertEqual(len(weights()[0]), 1026)
        for w in ("above", "and", "below", "beside"):
            self.assertEqual(len(plan(w)["groups"]), 1)
        self.assertNotEqual(plan("bird"), plan("bird", linked=False))

    def test_score_inputs(self):
        spec = json.loads((ROOT / "prompts.json").read_text())
        for aligned, key in [(True, "aligned"), (False, "original")]:
            digest = hashlib.sha256()
            for s in spec["seeds"]:
                for w in spec["words"]:
                    digest.update(decode(plan(w, s, aligned=aligned)).tobytes())
            self.assertEqual(digest.hexdigest(), spec["sha256"][key])


if __name__ == "__main__":
    unittest.main()
