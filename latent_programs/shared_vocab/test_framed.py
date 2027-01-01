"""Check whether a uniform rectangle is a backdrop or the margin of a photo."""

import unittest

import numpy as np

from .catalog import ROOT
from .library import Library
from .observe import Observer, framed_scene, read_image


class MarginTest(unittest.TestCase):
    def test_distributed_edges_and_corners(self):
        grid = np.indices((144, 192)) // 8
        inside = np.zeros((144, 192), bool)
        inside[6:-6, 6:-6] = True
        rgb = np.zeros((144, 192, 3), "u1")
        rgb[inside] = 160
        self.assertFalse(framed_scene(rgb, inside))
        rgb[inside & (grid[0] % 2 == grid[1] % 2)] = 60
        self.assertTrue(framed_scene(rgb, inside))
        missing = inside.copy()
        missing[-30:, :30] = missing[-30:, -30:] = False
        self.assertFalse(framed_scene(rgb, missing))
        small = inside.copy()
        small[:44] = False
        self.assertFalse(framed_scene(rgb, small))

    def test_isolated_part_with_complex_interior(self):
        obs = Observer(Library())
        j = next(
            i
            for i, row in enumerate(obs.rows)
            if row.get("part") == "right_head" and row["concept"] == "red_panda"
        )
        z, meta = obs.encode(obs.views[j, :, :, :3])
        self.assertFalse(meta.get("framed_scene"))
        self.assertEqual(z["instances"][0]["part"], "right_head")

    @unittest.skipUnless(
        (ROOT / "cache/contours/95185.jpg").exists(), "Local framed photograph"
    )
    def test_photo_margin_does_not_hide_the_chair(self):
        image = read_image(ROOT / "cache/contours/95185.jpg")
        z, meta = Observer(Library()).encode(image)
        self.assertTrue(meta["framed_scene"])
        self.assertEqual(z["instances"], [])
        names = [p.get("role") for p in z["structure"]["pieces"]]
        self.assertIn("chair", names)
        self.assertIn("chair_spindle", names)
