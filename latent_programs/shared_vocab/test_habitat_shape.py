"""Perturb the contacts, interruptions, supports and links independently."""

import unittest

import cv2 as cv
import numpy as np

from . import habitat_shape as hs


def fixture(slope=0.08, occlusion=True, noise=True, order=True):
    rgb = np.empty((120, 160, 3), np.float32)
    y, x = np.indices((120, 160))
    margin = y < 67 + (x - 80) * slope
    rgb[:] = [170, 98, 65]
    rgb[margin if order else ~margin] = [86, 140, 45]
    if noise:
        rgb += np.random.default_rng(92).normal(0, 7, (120, 160, 1))
    if occlusion:
        rgb[25:80, 61:81] = 219
    rgb = rgb.clip(0, 255).astype("u1")
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), rgb


def wall(lamps=(32, 66, 110), mount=True, light=True):
    gray = np.full((100, 160), 31, np.uint8)
    gray[6:35] = 110
    if light:
        for x in lamps:
            cv.circle(gray, (x, 26), 8, 240, -1)
    if mount:
        for x in lamps:
            gray[8:22, x - 1 : x + 2] = 24
            gray[15:22, x - 2 : x + 3] = 43
    return gray


class HabitatTests(unittest.TestCase):
    def test_surface_boundaries(self):
        for m in (-0.12, 0.08, 0.16):
            g, rgb = fixture(slope=m)
            hits = hs.detect(g, rgb)
            self.assertEqual(len(hits), 1)
            _, parts, _, details = hits[0]
            self.assertTrue(details["interrupted"])
            self.assertEqual([r for r, q in parts], ["outfield_grass", "infield_dirt"])
            a, b = [q for r, q in parts]
            np.testing.assert_allclose(a[2:][::-1], b[:2])
            np.testing.assert_allclose(
                b[:2, 1] * 120, 67 + m * np.array([-80, 80]), atol=2
            )
            self.assertFalse(hs.detect(g))
        for opts in ({"occlusion": False}, {"noise": False}, {"order": False}):
            self.assertFalse(hs.detect(*fixture(**opts)))

    def test_return_across_far_side(self):
        _, rgb = fixture(occlusion=False)
        rgb[20:31] = [174, 95, 81]
        g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        hits = hs.detect(g, rgb)
        self.assertEqual(len(hits), 1)
        _, parts, _, details = hits[0]
        self.assertTrue(details["other_contact"])
        self.assertFalse(details["interrupted"])
        self.assertEqual(parts[0][0], "dirt_track")

    def test_distinct_lamps(self):
        for opts in ({"mount": False}, {"light": False}, {"lamps": (32, 66)}):
            self.assertFalse(hs.detect(wall(**opts)))
        for gray in (wall(), cv.flip(wall(), 1)):
            hits = hs.detect(gray)
            self.assertEqual(len(hits), 1)
            _, parts, _, details = hits[0]
            self.assertEqual(details["aligned_fixtures"], 3)
            self.assertEqual(
                [r for r, q in parts],
                ["wall", "wall_light", "wall_light", "wall_light"],
            )
            for _, q in parts:
                self.assertTrue(np.all((q >= 0) & (q <= 1)))

    def test_lamps_need_localized_light_pools(self):
        g = wall()
        g[22:35] = 240
        self.assertIsNotNone(hs.align(hs.find(g)))
        self.assertFalse(hs.detect(g))

    def test_insert_surfaces_under_people(self):
        size = np.array([160, 120])
        g, rgb = fixture()
        ground = (
            {"form": "clay", "role": "ground"},
            np.array([[0, 50], [160, 50], [160, 120], [0, 120]]),
            "terrain",
        )
        person = (
            {"form": "fabric", "role": "person"},
            np.array([[5, 10], [11, 10], [11, 50], [5, 50]]),
            "person",
        )
        head = (
            {"form": "skin", "role": "person_head", "parent": 1},
            np.array([[5, 7], [11, 7], [11, 10], [5, 10]]),
            "head",
        )
        rows = [ground, person, head]
        found = hs.detect(g, rgb)
        updated = hs.insert(rows, size, found)
        self.assertEqual(updated[0][0], ground[0])
        self.assertEqual(updated[3][0], person[0])
        self.assertEqual(updated[4][0]["parent"], 3)
        self.assertEqual(rows[2][0]["parent"], 1)
        self.assertIs(hs.insert(updated, size, found), updated)
        crowded = [ground] * 95
        self.assertIs(hs.insert(crowded, size, found), crowded)
        traced = hs.insert(rows, size, found, trace=True)
        self.assertEqual(traced[1][2]["inferred_role"], "outfield_grass")
