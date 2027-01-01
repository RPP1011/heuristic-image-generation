"""Geometry controls for partial backgrounds and integer ownership."""

import unittest

import cv2 as cv
import numpy as np

from shared_vocab.skyline_shape import refine


def infer(rgb, rows):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    return refine(rows, gray.shape[::-1], gray, rgb, trace=True)


def landscape():
    rgb = np.zeros((120, 160, 3), np.uint8)
    rgb[:64] = np.array([12, 62, 124]) + np.arange(64)[:, None, None]
    rng = np.random.default_rng(1)
    rgb[64:] = rng.integers(32, 172, (56, 160, 1))
    return rgb


class SkylineTests(unittest.TestCase):
    def test_horizon_needs_gradient_and_far_side_detail(self):
        rgb = landscape()
        [(part, outline, trace)] = infer(rgb, [])
        self.assertEqual(part["role"], "sky")
        self.assertTrue(trace["uncertain"])
        self.assertLessEqual(len(outline), 12)
        self.assertAlmostEqual(outline[:, 1].max(), 64, delta=3)
        flat = rgb.copy()
        flat[:64] = flat[33]
        empty = []
        self.assertIs(infer(flat, empty), empty)
        rgb[64:] = 50
        self.assertIs(infer(rgb, empty), empty)

    def test_gap_and_parent_offsets(self):
        rgb = np.full((120, 160, 3), [43, 83, 26], "u1")
        rgb[36:92, :60] = 245
        rgb[28:82, 106:] = 245
        form = np.array([[62, 0], [106, 0], [106, 110], [62, 110]])
        before = [
            ({"form": "wood", "role": "branch"}, form, "trunk"),
            ({"form": "green", "parent": 0}, form, "leaf"),
        ]
        after = infer(rgb, before)
        self.assertEqual(len(after), 3)
        self.assertEqual(after[0][0]["role"], "sky")
        self.assertEqual(after[0][2]["openings"], 2)
        self.assertEqual(after[2][0]["parent"], 1)
        self.assertEqual(before[1][0]["parent"], 0)
        self.assertIs(after[2][1], before[1][1])
        self.assertIs(infer(rgb, after), after)
        rgb[28:82, 106:] = [43, 83, 26]
        self.assertIs(infer(rgb, before), before)

    def test_room_and_wave_controls(self):
        rgb = landscape()
        wall = [
            (
                {"role": "wall", "form": "plaster"},
                np.array([[0, 0], [160, 0], [160, 120], [0, 120]]),
                "plane",
            )
        ]
        self.assertIs(infer(rgb, wall), wall)
        rgb[-30:] = rgb[:30]
        self.assertEqual(infer(rgb, []), [])

    def test_broken_roofline(self):
        g = np.tile(np.array([25, 25, 112, 112], "u1"), (120, 40))
        g[:10] = 241
        for x in range(0, 160, 20):
            g[:38, x : x + 12] = 241
        [(a, _, meta)] = infer(cv.cvtColor(g, cv.COLOR_GRAY2RGB), [])
        self.assertEqual(a["role"], "sky")
        self.assertGreater(meta["vertical_edges"], 0.2)
        g[:38] = 241
        self.assertEqual(infer(cv.cvtColor(g, cv.COLOR_GRAY2RGB), []), [])
