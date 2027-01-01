"""Controls for weaker profile proposals conditioned on known heads."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import companion_shape as rule
from .catalog import ROOT
from .feline import locate_all
from .generalize_study import image


class CompanionShape(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((120, 160), "u1")
        self.first = {"center": [128.0, 40.0], "size": 42.0}

    def test_no_unconditional_scan(self):
        with patch.object(rule, "_paired") as scan:
            self.assertEqual(list(rule.nearby(self.frame, [])), [])
            scan.assert_not_called()

    def test_regular_clutter(self):
        y, x = np.indices(self.frame.shape)
        for gray in [self.frame, (((x // 12 + y // 9) % 2) * 240).astype("u1")]:
            self.assertFalse(list(rule.nearby(gray, [self.first])))

    def test_spurious_profile_without_upright_support(self):
        hit = {"center": [39.0, 40.0], "size": 34.0, "score": 3.0}
        prone = np.array([[22, 28], [72, 28], [80, 62], [22, 66]], "f")
        with (
            patch.object(rule, "_paired", return_value=[(1.4, 39.0, 40.0, 32.0)]),
            patch.object(rule, "_fits", return_value=[hit]),
        ):
            for torso in (None, prone):
                with patch.object(rule, "consensus", return_value=torso):
                    self.assertFalse(list(rule.nearby(self.frame, [self.first])))

    @unittest.skipUnless(
        (ROOT / "cache/contours/94651.jpg").exists(), "requires local image"
    )
    def test_upright_companion_and_reflection(self):
        photo = cv.cvtColor(image(94651, True), cv.COLOR_RGB2GRAY)
        for frame, side in [(photo, 1), (photo[:, ::-1].copy(), -1)]:
            accepted = locate_all(frame)
            [(hit, body)] = rule.nearby(frame, accepted)
            self.assertEqual(len(hit["votes"]), 5)
            self.assertAlmostEqual(sum(hit["votes"]), hit["refined"])
            self.assertEqual(len(hit["ears"]), 2)
            self.assertGreater(side * hit["offset_cells"], 0)
            self.assertTrue(3 <= len(body) <= 12)
            self.assertGreaterEqual(
                cv.pointPolygonTest(body, tuple(hit["center"]), False), 0
            )
            self.assertFalse(list(rule.nearby(frame, [*accepted, hit])))

    @unittest.skipUnless(
        (ROOT / "cache/inverse_frames/33111-frame.rgb.png").exists(),
        "requires local image",
    )
    def test_background_edges_do_not_add_a_head(self):
        frame = cv.cvtColor(image(33111, False), cv.COLOR_RGB2GRAY)
        shifted = np.pad(frame, ((1, 0), (1, 0)), mode="edge")[:-1, :-1]
        for variant in [frame, shifted, cv.convertScaleAbs(frame, alpha=1.1)]:
            accepted = locate_all(variant)
            self.assertTrue(accepted)
            self.assertFalse(list(rule.nearby(variant, accepted)))
