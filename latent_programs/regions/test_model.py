"""Integration checks for program-level controls using tiny synthetic atoms."""

import json
import unittest

import numpy as np

from codec import manual
from regions.model import RegionModel, layout


def fixture():
    model = RegionModel.__new__(RegionModel)
    model.book = manual()
    model.classes = {}
    model.bank = {}
    for i, label in enumerate(("urn", "plinth")):
        model.classes[label] = [{"annotation": i, "mass": 2, "quality": 1}]
        model.bank[f"c{i}"] = np.full((3, 3, 5), 9, np.uint8)
        model.bank[f"m{i}"] = np.packbits(np.ones((12, 12), np.uint8))
    return model


class ControlTests(unittest.TestCase):
    def test_binding_and_replay(self):
        model = fixture()
        image, p = model.generate("an amber urn left of a green plinth", 122)
        self.assertEqual([layer["color"] for layer in p["layers"]], ["amber", "green"])
        self.assertEqual(
            image.tobytes(), model.render(json.loads(json.dumps(p))).tobytes()
        )
        other, q = model.generate("a silver urn left of a green plinth", 122)
        p["layers"][0]["color"] = "silver"
        self.assertEqual(p, q)
        diff = np.asarray(image) != np.asarray(other)
        self.assertTrue(diff[:, :512].any())
        self.assertFalse(diff[:, 512:].any())

    def test_flip_relation(self):
        model = fixture()
        for axis, sides in enumerate([("left of", "right of"), ("above", "below")]):
            for i, side in enumerate(sides):
                a, b = model.compile(f"an urn {side} a plinth", 7)["layers"]
                self.assertEqual(a["center"][axis] < b["center"][axis], i == 0)

    def test_geometry(self):
        for n in range(1, 65):
            cells = layout([1.25] * n, None)
            self.assertEqual(len(set(cells)), n)
            for x, y, w, h in cells:
                self.assertTrue(0 <= x - w / 2 <= x + w / 2 <= 1)
                self.assertTrue(0 <= y - h / 2 <= y + h / 2 <= 1)

    def test_unknowns_are_visible_failures(self):
        self.assertFalse(fixture().compile("a rock formation", 9)["layers"])
