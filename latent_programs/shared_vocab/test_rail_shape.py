"""Require independently measured carriage, openings and rail contacts."""

import unittest

import numpy as np

from .rail_shape import propose


def carriage(vertical_shift=0, with_running_gear=True, perspective=True):
    g = np.full((110, 160), 200, dtype="u1")
    y, x = np.indices(g.shape)
    delta = (x - 80) * 0.12 if perspective else np.zeros_like(x)
    top = 26 + vertical_shift + delta
    bottom = 79 + vertical_shift - delta
    level = (y - top) / (bottom - top)
    g[(level >= 0) & (level < 1)] = 140
    g[(level > 0.59) & (level < 0.66)] = 82
    g[(level > 0.23) & (level < 0.46) & ((x % 17) > 5)] = 45
    if with_running_gear:
        under = (level > 0.75) & (level < 1)
        g[under] = 20 + ((x[under] // 4) % 2) * 32
    g[(level > 1.16) & (level < 1.22)] = 77
    g[(level > 1.32) & (level < 1.39)] = 63
    return g


class RailTest(unittest.TestCase):
    def test_finds_measured_carriage(self):
        for delta in (-6, 0, 6):
            for image in [carriage(delta), carriage(delta)[:, ::-1].copy()]:
                result = list(propose(image))
                self.assertEqual(len(result), 1)
                score, pieces = result[0]
                self.assertGreater(score, 0.0)
                names = [role for role, _ in pieces]
                self.assertEqual(names[0], "train")
                self.assertIn("train_undercarriage", names)
                self.assertEqual(names.count("train_window"), 9)
                for role, poly in pieces:
                    self.assertTrue(3 <= len(poly) <= 12)
                    self.assertTrue(
                        np.all(poly >= 0) and np.all(poly <= image.shape[::-1])
                    )
                    if role == "train_window":
                        x, y = np.rint(poly.mean(0)).astype(int)
                        self.assertEqual(image[y, x], 45)

    def test_windowless_wagons_need_running_gear(self):
        image = np.full((110, 160), 190, dtype="u1")
        y, x = np.indices(image.shape)
        top = 27 + (x - 80) * 0.22
        bottom = 70 - (x - 80) * 0.08
        level = (y - top) / (bottom - top)
        body = (level > 0) & (level < 1)
        image[body] = 65 + ((x[body] // 12) % 2) * 34
        self.assertFalse(list(propose(image)))
        gear = (level > 0.70) & (level < 1)
        image[gear] = 20 + ((x[gear] // 3) % 2) * 61
        _, family = next(propose(image))
        self.assertEqual(family[0][0], "train")
        self.assertNotIn("train_window", [role for role, _ in family])

    def test_requires_structure(self):
        for image in [
            carriage(with_running_gear=False),
            carriage(perspective=False),
            np.full((120, 160), 155, "u1"),
        ]:
            self.assertEqual(list(propose(image)), [])

    def test_missing_window_is_not_interpolated(self):
        image = carriage()
        image[37:54, 74:85] = 140
        _, family = next(propose(image))
        self.assertEqual(sum(r == "train_window" for r, _ in family), 8)
        self.assertFalse(
            any(
                q[:, 0].min() < 79 < q[:, 0].max()
                for role, q in family
                if role == "train_window"
            )
        )
