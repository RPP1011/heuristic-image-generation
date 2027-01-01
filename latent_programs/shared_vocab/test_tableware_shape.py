"""Structural controls for repeated dishes, support boundaries and glass ownership."""

import unittest

import cv2
import numpy as np

from . import goblet_shape, plate_shape, tableware_shape


def place_settings(squash, edge):
    y, x = np.mgrid[:144, :160]
    gray = np.full((144, 160), 42, np.uint8)
    mask = np.hypot(x - 80, (y - 72) / squash) < 60
    if edge:
        gray[mask] = 142
    else:
        gray[:] = 142
    gray[58:85, 66:95] = np.random.default_rng(24).integers(12, 246, (27, 29))
    plates = []
    for dx, dy in ((-30, -30), (-30, 30), (30, -30), (30, 30)):
        center = (80 + dx, round(72 + dy * squash))
        cv2.ellipse(gray, center, (10, round(10 * squash)), 0, 0, 360, 240, -1)
        theta = np.arange(12) * np.pi / 6
        plates.append(
            np.stack((10 * np.cos(theta), 10 * squash * np.sin(theta)), axis=1) + center
        )
    return gray, plates


class TablewareTest(unittest.TestCase):
    def test_outer_boundary_is_separate_evidence(self):
        for aspect in (1, 0.7):
            g, plates = place_settings(aspect, True)
            support = plate_shape.table(g, plates)
            self.assertIsNotNone(support)
            _, poly = support
            np.testing.assert_allclose(poly.mean(0), [80, 72], atol=4)
            np.testing.assert_allclose(
                np.ptp(poly, axis=0), [120, 120 * aspect], atol=6
            )
            self.assertIsNone(plate_shape.table(g, plates[:2]))
            g, plates = place_settings(aspect, False)
            self.assertIsNone(plate_shape.table(g, plates))

    def test_tiny_and_flat_controls(self):
        for dims in ((3, 160), (160, 11), (17, 24), (120, 160)):
            self.assertEqual(tableware_shape.detect(np.full(dims, 112, "u1")), [])

    def test_shared_shape_and_duplicate_checks(self):
        size = np.array([160, 144])
        glass = goblet_shape.shape((45, 65, 48, 0), size)
        self.assertEqual([role for role, _ in glass], ["wine_glass", "glass_bowl"])
        other = goblet_shape.shape((95, 65, 48, 0), size)
        for (_, a), (_, b) in zip(glass, other, strict=True):
            np.testing.assert_allclose((b - a) * size, np.tile([50, 0], (len(a), 1)))
        _, plates = place_settings(1, True)
        found = [
            (1.5, glass, "measured", {}),
            (1.3, other, "measured", {}),
            (4.0, [("plate", plates[0] / size)], "dish", {}),
        ]
        old = [
            ({"role": "person"}, plates[2], "old"),
            ({"role": "person_head", "parent": 0}, plates[3], "old"),
        ]
        rows = tableware_shape.insert(old, size, found, trace=True)
        self.assertEqual(
            [p["role"] for p, _, _ in rows],
            [
                "plate",
                "wine_glass",
                "glass_bowl",
                "wine_glass",
                "glass_bowl",
                "person",
                "person_head",
            ],
        )
        self.assertEqual([p["parent"] for p, _, _ in rows if "parent" in p], [1, 3, 5])
        self.assertIs(tableware_shape.insert(rows, size, found), rows)
        full = old[:1] * 95
        self.assertIs(tableware_shape.insert(full, size, found[:1]), full)

    def test_pair_vocabulary_and_profile_order(self):
        pairs, model = goblet_shape.parameters()
        self.assertEqual(pairs.shape, (14, 5, 256))
        self.assertTrue(np.all(pairs[:, :, 100:] == 0))
        self.assertEqual(len(model["checks"]), 120)
        g, _ = place_settings(0.8, True)
        windows = goblet_shape.find(goblet_shape.fields(g), pairs)
        x = goblet_shape.describe(g, windows)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertEqual(len(x), len(windows))
        np.testing.assert_allclose(x[::-1], goblet_shape.describe(g, windows[::-1]))
