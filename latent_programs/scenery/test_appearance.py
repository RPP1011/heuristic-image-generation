"""Compositing checks on generated shapes only."""

import json
import unittest

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from scenery.appearance import composite


class AppearanceTests(unittest.TestCase):
    def setUp(self):
        self.bg = Image.new("RGB", (240, 200), (205, 190, 170))
        self.patch = Image.new("RGBA", (120, 120), (255, 255, 255, 0))
        ink = (120, 60, 30, 255)
        draw = ImageDraw.Draw(self.patch)
        draw.rectangle((10, 10, 109, 65), fill=ink)
        for x in (15, 80):
            draw.rectangle((x, 65, x + 19, 109), fill=ink)

    def test_locality_and_contacts(self):
        old_bg, old_patch = self.bg.copy(), self.patch.copy()
        result, trace = composite(self.bg, self.patch, (60, 20))
        json.dumps(trace, allow_nan=False)
        self.assertEqual(self.bg, old_bg)
        self.assertEqual(self.patch, old_patch)
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, self.bg.size)
        box = ImageChops.difference(result, self.bg).getbbox()
        self.assertEqual(tuple(trace["support_box"]), box)
        self.assertEqual(trace["ground_y"], 129)
        self.assertTrue(50 <= box[0] and box[2] <= 190)
        self.assertTrue(box[1] == 30 and 130 < box[3] < 145)
        # Shadow just below each foot, with open air between feet.
        red = np.asarray(result)[..., 0]
        for x in (85, 150):
            self.assertLess(red[130, x], red[130, 120])
            self.assertLess(red[130, x], red[134, x])
        self.assertEqual(red[115, 120], 205)

    def test_color_and_exposure(self):
        for level in (5, 240):
            bg = Image.new("RGB", self.bg.size, (level,) * 3)
            out, trace = composite(bg, self.patch, (50, 20))
            gain = trace["gain"]
            self.assertTrue(0.87 <= gain <= 1.13)
            self.assertEqual(gain > 1, level == 240)
            np.testing.assert_allclose(
                out.getpixel((80, 50)), np.array([120, 60, 30]) * gain, atol=0.51
            )

    def test_alpha_baseline(self):
        self.patch.putalpha(128)
        expected = self.bg.copy()
        expected.paste(self.patch, (-22, 15), self.patch)
        out, trace = composite(self.bg, self.patch, (-22, 15), amount=0)
        self.assertEqual(out, expected)
        self.assertEqual(trace["shadow_peak"], 0)

    def test_overhang_equals_crop_on_uniform_background(self):
        large = Image.new("RGB", (600, 600), self.bg.getpixel((0, 0)))
        for x, y in [(-26, -35), (155, 20), (20, 145)]:
            full, _ = composite(large, self.patch, (x + 150, y + 150))
            clipped, trace = composite(self.bg, self.patch, (x, y))
            self.assertEqual(clipped, full.crop((150, 150, 390, 350)))
            self.assertEqual(
                tuple(trace["support_box"]),
                ImageChops.difference(clipped, self.bg).getbbox(),
            )

    def test_empty_or_invisible(self):
        for patch, xy in [
            (self.patch, (300, 0)),
            (self.patch, (-111, 0)),
            (Image.new("RGBA", (8, 8)), (0, 0)),
        ]:
            out, trace = composite(self.bg, patch, xy)
            self.assertEqual(out, self.bg)
            self.assertEqual(trace["support_box"], [0, 0, 0, 0])
