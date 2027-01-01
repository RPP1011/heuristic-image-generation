"""Check the local car and door bindings without using source photos."""

import unittest

import numpy as np

from .freight_shape import refine


def train():
    return [
        ("train", np.array([(0.0, 18.0), (159.0, 18.0), (159.0, 82.0), (0.0, 82.0)]))
    ]


def boxcars():
    gray = np.full((105, 160), 213, "u1")
    for x, y in ((9, 21), (83, 24)):
        gray[y:73, x : x + 62] = 111
        gray[y + 5 : 65, x + 20 : x + 36] = 13
        gray[73:78, x + 2 : x + 60] = 75
    return gray


class FreightTest(unittest.TestCase):
    def test_measured_openings_move_with_cars(self):
        for shift in (-4, 0, 6):
            image = np.roll(boxcars(), shift, axis=1)
            original = train()
            found = refine(image, original)
            self.assertEqual(len(original), 1)
            self.assertIs(found[0], original[0])
            self.assertEqual(
                [p[0] for p in found],
                ["train", "freight_car", "cargo_door", "freight_car", "cargo_door"],
            )
            for j, center in [(1, 37), (3, 111)]:
                _, car = found[j]
                _, door, parent = found[j + 1]
                self.assertEqual(parent, j)
                self.assertAlmostEqual(door[:, 0].mean(), center + shift, delta=1.1)
                self.assertTrue(np.all(door.min(0) >= car.min(0)))
                self.assertTrue(np.all(door.max(0) <= car.max(0)))

    def test_no_interpolation_for_missing_bays(self):
        image = boxcars()
        image[28:67, 102:120] = 111
        found = refine(image, train())
        self.assertEqual([p[0] for p in found], ["train", "freight_car", "cargo_door"])
        self.assertLess(found[2][1][:, 0].max(), 70)

    def test_open_gap_is_not_a_door(self):
        image = boxcars()
        image[56:, 29:45] = 13
        image[56:, 103:119] = 13
        self.assertNotIn("cargo_door", [p[0] for p in refine(image, train())])

    def test_adjacent_flat_loads_require_more_than_a_single_plane(self):
        image = np.full((105, 160), 200, "u1")
        image[20:70:4] = 130
        image[21:70:4] = 130
        image[70:82] = 20
        image[20:70, 8:40] = 65
        self.assertEqual(len(refine(image, train())), 1)
        image[20:70, 80:130] = 75
        found = refine(image, train())
        self.assertEqual([p[0] for p in found], ["train", "freight_car"])
        self.assertGreater(np.ptp(found[1][1][:, 0]), 60)

    def test_uniform_and_window_bands_are_not_cargo(self):
        image = np.full((105, 160), 114, "u1")
        image[:24] = 207
        image[70:82] = 25
        image[82:] = 187
        self.assertEqual(len(refine(image, train())), 1)
        for x in range(8, 144, 17):
            image[30:41, x : x + 11] = 14
        self.assertEqual(len(refine(image, train())), 1)
