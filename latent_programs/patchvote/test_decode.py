"""Check the independent reference and material, layer, and score interventions."""

import unittest

import numpy as np

from discovery.review import SET
from integrity.score import read
from seams.test_seams import manual

from . import decode, readout
from .data import ROOT


class TestLayers(unittest.TestCase):
    def test_independence(self):
        blocked = set(SET["train"]) | set(read(ROOT / "split.json")["test_ids"])
        for ids in SET["lessons"].values():
            blocked.update(ids)
        with np.load(ROOT / "readout.npz") as d:
            self.assertFalse(blocked & set(d["ids"]))
            self.assertEqual(len(d["ids"]), 7261)
            self.assertEqual(len(set(zip(d["ids"], d["labels"], strict=True))), 7261)
            self.assertEqual(d["words"].tolist(), decode.WORDS)
            self.assertTrue(min(d["counts"]) > 0)
            self.assertEqual(d["means"].shape, (80, 670))

    def test_layers(self):
        z = manual()
        images = decode.variants(z, 706)
        self.assertEqual(images[0]["groups"], z["groups"][:1])
        self.assertEqual(images[1]["groups"], z["groups"][1:])
        self.assertEqual(images, decode.variants(z, 706))
        for left, right in zip(images[1]["groups"], images[2]["groups"], strict=True):

            def positions(g):
                return [
                    {k: v for k, v in p.items() if k not in decode.KEYS}
                    for p in g["parts"]
                ]

            def tuples(g):
                return sorted(
                    (p["type"], tuple(p["rgb"]), tuple(p["gain"])) for p in g["parts"]
                )

            self.assertEqual(positions(left), positions(right))
            self.assertEqual(tuples(left), tuples(right))

    def test_scores(self):
        a = np.array([0.0, 3.0, 1.0, 2.0, -1.0, -1.0])
        b = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(readout.assignment(a, b, 1, 0), [1.0])
        np.testing.assert_array_equal(readout.assignment(a, b, 0, 1), [0.0])
        np.testing.assert_array_equal(readout.assignment(a, a, 0, 1), [0.5])
        np.testing.assert_allclose(readout.ranks(a, 4), [0.1, 0, 0.5])
        np.testing.assert_allclose(
            readout.ranks(np.ones(80), 12), [0.5, 1 / 80, 5 / 80]
        )
        self.assertEqual(readout.evaluate(), read(ROOT / "readout.json"))

    def test_calibration(self):
        from .calibration import summarize

        for d in read(ROOT / "calibration.json").values():
            self.assertEqual(set(d["missing"]), set(decode.WORDS) - set(d["rows"]))
            self.assertEqual(
                summarize(d["rows"]),
                {k: v for k, v in d.items() if k not in ("rows", "missing")},
            )
