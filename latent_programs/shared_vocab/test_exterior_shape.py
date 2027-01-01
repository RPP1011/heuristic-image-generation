"""Independent synthetic controls for outlines, repetitions and insertion."""

import unittest

import cv2
import numpy as np

from . import dome_shape, exterior_shape, facade_shape


def umbrellas(color, background, slope):
    # Two unrelated, unconnected silhouettes. No pole or ground is given.
    scene = np.full((110, 160, 3), background, np.uint8)
    for x in (42, 118):
        u = np.arange(-26, 27)
        base = 52 + slope * u
        top = np.column_stack([x + u, base - 15 + 0.018 * u**2])
        poly = np.vstack([top, [x + 25, base[-1]], [x - 25, base[0]]])
        cv2.fillPoly(scene, [np.rint(poly).astype("i4")], color)
    return scene


class ExteriorTest(unittest.TestCase):
    def test_inclined_rims_without_a_preferred_hue(self):
        for color, background in [
            ((10, 10, 10), 235),
            ((213, 213, 213), 60),
            ((234, 36, 30), 100),
            ((30, 234, 36), 100),
        ]:
            for slope in (-0.21, 0, 0.10):
                records = dome_shape.detect(umbrellas(color, background, slope))
                self.assertEqual(len(records), 2)
                centers = sorted(poly[:, 0].mean() * 160 for _, poly, _ in records)
                np.testing.assert_allclose(centers, [42, 118], atol=2)
                for _, q, details in records:
                    self.assertGreaterEqual(details["persistence"], 3)
                    self.assertTrue(np.all((q >= 0) & (q <= 1)))
                    np.testing.assert_allclose(
                        (q[8, 1] - q[0, 1]) * 110 / 52, slope, atol=0.06
                    )

    def test_rectangles_are_not_canopies(self):
        image = np.full((110, 160, 3), 210, np.uint8)
        image[32:52, 20:78] = 62
        self.assertEqual(dome_shape.detect(image), [])
        self.assertEqual(exterior_shape.detect(image[:3]), [])

    def test_second_floor_is_required(self):
        scene = np.full((110, 160), 191, np.uint8)
        for x in range(28, 111, 14):
            scene[20:30, x : x + 6] = 64
        self.assertEqual(facade_shape.detect(scene), [])
        scene[38:48] = scene[20:30]
        observations = exterior_shape.detect(cv2.cvtColor(scene, cv2.COLOR_GRAY2RGB))
        self.assertEqual([r[0] for r in observations], ["building"])
        self.assertGreaterEqual(observations[0][-1]["paired_openings"], 3)
        self.assertGreater(observations[0][1][:, 0].min(), 0)
        self.assertLess(observations[0][1][:, 1].max(), 0.5)

    def test_ownership_duplicates_and_capacity(self):
        size = np.array([160, 110])
        poly = np.array([[2, 1], [23, 1], [23, 19], [2, 19]])
        previous = [
            ({"role": "sky"}, poly, "old"),
            ({"role": "person"}, poly, "old"),
            ({"parent": 1, "role": "person_head"}, poly, "old"),
        ]
        offered = [
            ("building", poly / size, facade_shape.RULE, 4.5, {}),
            ("umbrella", poly / size, dome_shape.RULE, 1.2, {}),
        ]
        revised = exterior_shape.insert(previous, size, offered, trace=True)
        self.assertEqual(
            [p["role"] for p, _, _ in revised],
            ["sky", "building", "umbrella", "person", "person_head"],
        )
        self.assertTrue(revised[2][2]["uncertain"])
        self.assertEqual(revised[-1][0]["parent"], 3)
        self.assertEqual(previous[-1][0]["parent"], 1)
        self.assertIs(exterior_shape.insert(revised, size, offered), revised)
        full = previous[:1] * 96
        self.assertIs(exterior_shape.insert(full, size, offered), full)
