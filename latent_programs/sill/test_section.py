"""Checks for fitting boundaries, interventions and the unchanged decoder."""

import json
import unittest

import numpy as np
from PIL import Image

from .assess import OUT, edits
from .fit import BOTTOM, HOLD, TOP, TRAIN, fit
from .program import render
from .shade import GAP, SIDES
from .shade import fit as shade


class SectionTests(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(len(np.intersect1d(TRAIN, HOLD)), 0)
        self.assertEqual(len(np.intersect1d(GAP, SIDES)), 0)
        self.assertEqual(len(np.intersect1d(SIDES, HOLD)), 0)
        self.assertTrue(np.all(HOLD % 4 == np.arange(24) % 4))

    def test_replay(self):
        for name in [
            "level",
            "tilted",
            "section",
            "varying",
            "shade",
            "dimmed",
            "moved",
        ]:
            p = json.loads((OUT / (name + ".json")).read_text())
            np.testing.assert_array_equal(
                render(p), np.asarray(Image.open(OUT / (name + ".png")))
            )

    def test_edit(self):
        p = json.loads((OUT / "shade.json").read_text())
        edits(p)
        without = {k: v for k, v in p.items() if k != "shade"}
        self.assertEqual(without, json.loads((OUT / "varying.json").read_text()))
        np.testing.assert_array_equal(render(p)[:, :192], render(without)[:, :192])

    def test_omit(self):
        ref = np.array(Image.open("run/one_to_one/reference.png"))
        ref[:, HOLD] = 0
        ref[:, GAP] = 0
        result = fit(ref[TOP:BOTTOM, TRAIN])
        final = shade(result["varying"], ref[:, SIDES])
        self.assertEqual(final, json.loads((OUT / "shade.json").read_text()))


if __name__ == "__main__":
    unittest.main()
