"""Synthetic tests for the optional two-layer support constraint."""

import json
import unittest
from copy import deepcopy

import numpy as np
from PIL import Image

from relations.contact import dock


class Silhouettes:
    def __init__(self):
        self.alpha = np.zeros((2, 100, 100), dtype=np.uint8)
        self.alpha[0, 8:74, 15:85] = 255
        self.alpha[1, 35:95, 5:95] = 255

    def decode_layer(self, layer):
        image = Image.new("RGBA", (100, 100))
        image.putalpha(Image.fromarray(self.alpha[layer["annotation"]]))
        return image


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.model = Silhouettes()
        self.p = {
            "resolution": 500,
            "layers": [
                {
                    "center": [0.1, 0.6],
                    "size": [0.2, 0.2],
                    "annotation": 0,
                    "flip": True,
                },
                {
                    "center": [0.7, 0.4],
                    "size": [0.4, 0.3],
                    "annotation": 1,
                    "color": "teal",
                },
            ],
        }

    def run_edit(self):
        original = deepcopy(self.p)
        q = dock(self.model, self.p)
        self.assertEqual(self.p, original)
        self.assertEqual(json.loads(json.dumps(q, allow_nan=False)), q)
        self.assertEqual(q["draw_order"], [1, 0])
        for before, after in zip(original["layers"], q["layers"], strict=True):
            np.testing.assert_allclose(
                np.array(before["size"]) * q["contact"]["scale"], after["size"]
            )
            for key in before.keys() - {"center", "size"}:
                self.assertEqual(before[key], after[key])
            center, size = np.asarray(after["center"]), np.asarray(after["size"])
            self.assertTrue((center - size / 2 >= 0).all())
            self.assertTrue((center + size / 2 <= 1).all())
        trace = q["contact"]["after"]
        self.assertGreater(trace["overlap_pixels"], 0)
        self.assertLess(trace["overlap_fraction"], 0.026)
        return q

    def test_uses_silhouettes_not_boxes(self):
        q = self.run_edit()
        self.assertEqual(q["contact"]["scale"], 1)
        self.assertEqual(q["contact"]["before"]["shared_columns"], 0)
        self.assertIsNone(q["contact"]["before"]["gap_q10_px"])
        self.assertEqual(q["contact"]["after"]["gap_q10_px"], -1)
        a, b = q["layers"]
        self.assertLess(b["center"][1] - a["center"][1], 0.16)

    def test_single_protrusion_does_not_hold_up_whole_object(self):
        self.model.alpha[0, 74:99, 50] = 255
        q = self.run_edit()
        self.assertLessEqual(q["contact"]["after"]["gap_q10_px"], 0)

    def test_large_subjects_shrink_together(self):
        self.model.alpha[:] = 255
        self.p["layers"][0]["size"] = [0.48, 0.78]
        self.p["layers"][1]["size"] = [0.84, 0.67]
        self.assertLess(self.run_edit()["contact"]["scale"], 1)

    def test_invalid_inputs(self):
        self.model.alpha[0] = 0
        with self.assertRaises(ValueError):
            dock(self.model, self.p)
        self.p["layers"].pop()
        with self.assertRaises(ValueError):
            dock(self.model, self.p)
