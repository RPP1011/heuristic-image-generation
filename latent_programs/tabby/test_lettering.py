"""Text is geometry. Check its sample ownership and the original codec path."""

import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .check import blocks, cells
from .large import wide_roundtrip
from .program import edited, render, signal, visibility
from .text_examples import OUT, bus_example


def plain():
    return {
        "groups": {
            "root": {"pivot": [128, 128], "turn_deg": 0},
            "label": {"parent": "root", "pivot": [128, 128]},
        },
        "surfaces": {
            "page": {
                "parent": "root",
                "depth": 1,
                "outline": [-2, -2, 258, -2, 258, 258, -2, 258],
                "tilt": False,
                "tone": {"base": [241, 240, 239]},
            },
            "label": {
                "parent": "label",
                "depth": 2,
                "outline": [28, 78, 228, 78, 228, 178, 28, 178],
                "text": {"value": "O"},
                "tone": {"base": [7, 30, 70]},
            },
        },
    }


class TextTests(unittest.TestCase):
    def test_holes_and_occlusion(self):
        p = plain()
        ids = visibility(p)
        self.assertEqual(ids[256, 256], 1)
        self.assertEqual(ids[165, 256], 2)
        p["surfaces"]["post"] = {
            "parent": "root",
            "depth": 3,
            "outline": [110, 0, 145, 0, 145, 256],
        }
        original = visibility(p)
        self.assertEqual(original[165, 256], 3)
        self.assertTrue((original == 2).any())
        p["surfaces"] = dict(reversed(p["surfaces"].items()))
        np.testing.assert_array_equal(visibility(p) == 2, original == 2)

    def test_transform_and_resolution(self):
        p = plain()
        p["surfaces"]["label"]["text"] = {
            "value": "Boarding",
            "font": "sans-bold",
            "arch": 0.22,
        }
        p["surfaces"]["label"]["outline"] = [20, 19, 181, 34, 184, 89, 15, 72]
        q = edited(p, {"groups/root/turn_deg": 90})
        for size in (256, 1024):
            ids = visibility(p, size=size)
            self.assertTrue((ids == 2).any())
            np.testing.assert_array_equal(
                np.rot90(ids == 2), visibility(q, size=size) == 2
            )
        self.assertEqual(p["groups"]["root"]["turn_deg"], 0)

    def test_alignment_and_explicit_lines(self):
        p = plain()
        spec = p["surfaces"]["label"]["text"]
        spec["value"] = "B\nB"
        centers = []
        for align in ["left", "center", "right"]:
            spec["align"] = align
            rows, cols = np.where(visibility(p) == 2)
            self.assertTrue((np.diff(np.unique(rows)) > 5).any())
            centers.append(cols.mean())
        self.assertLess(centers[0], centers[1])
        self.assertLess(centers[1], centers[2])
        spec["value"] = " "
        self.assertFalse((visibility(p) == 2).any())

    def test_unicode_and_errors(self):
        p = plain()
        a = edited(p, {"surfaces/label/text/value": "Café"})
        b = edited(p, {"surfaces/label/text/value": "Cafe\u0301"})
        np.testing.assert_array_equal(visibility(a), visibility(b))
        for spec in [
            {"value": "🛑"},
            {"value": "X", "arch": 1},
            {"value": "X", "fit": "oops"},
            {"value": "X", "font": "bogus"},
            {"value": "X", "color": "red"},
            {},
        ]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                visibility(edited(p, {"surfaces/label/text": spec}))
        with self.assertRaises(ValueError):
            visibility(edited(p, {"surfaces/label/outline": [0, 0, 20, 40, 45, 60]}))

    def test_sign_codec(self):
        p = json.loads((OUT / "scene.json").read_text())
        field = signal(p)
        np.testing.assert_array_equal(wide_roundtrip(field), render(p))
        np.testing.assert_array_equal(
            render(p), np.asarray(Image.open(OUT / "sign.png"))
        )
        q = edited(p, json.loads((OUT / "sign.patch.json").read_text()))
        self.assertFalse(np.array_equal(render(p), render(q)))

    def test_bus_rename(self):
        p = bus_example()
        self.assertEqual(p, json.loads((OUT / "bus.json").read_text()))
        q = edited(p, json.loads((OUT / "rename.patch.json").read_text()))
        i = list(p["surfaces"]).index("maker") + 1
        support = (visibility(p) == i) | (visibility(q) == i)
        a, b = render(p), render(q)
        np.testing.assert_array_equal(a, np.asarray(Image.open(OUT / "bus.png")))
        change = (a != b).any(2)
        self.assertTrue(change.any())
        self.assertFalse(change[~blocks(cells(support))].any())
        old = Path("run/folio/bus")
        np.testing.assert_array_equal(
            render(json.loads((old / "scene.json").read_text())),
            np.asarray(Image.open(old / "image.png")),
        )


if __name__ == "__main__":
    unittest.main()
