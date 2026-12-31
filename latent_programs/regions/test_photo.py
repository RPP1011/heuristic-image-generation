"""Synthetic tests for fail-closed color selection and local editing."""

import json
import unittest

import numpy as np

from regions.photo import EditRefused, edit_photo


class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.photo = np.full((25, 43, 3), 180, dtype=np.uint8)
        self.photo[1:8, 3:13] = (180, 30, 25)
        self.photo[13:25, 29:43] = (192, 25, 29)
        self.photo[0, 0] = (225, 5, 5)  # dust

    def test_direction_and_clipped_grid(self):
        for location in ["right", "bottom"]:
            before = self.photo.copy()
            out, mask, report = edit_photo(
                self.photo, f"Change the red patch on the {location} to blue."
            )
            self.assertEqual(
                json.loads(json.dumps(report))["box_xyxy"], [29, 13, 43, 25]
            )
            self.assertEqual(report["components"], 2)
            self.assertEqual(mask.sum(), 12 * 14)
            self.assertTrue(np.all(out[..., 2][mask] > out[..., 0][mask]))
            np.testing.assert_array_equal(out[~mask], before[~mask])
            np.testing.assert_array_equal(before, self.photo)

    def test_hue_wrap_and_residual(self):
        x = self.photo.copy()
        x[1, 4] = (210, 25, 30)
        x[1, 5] = (225, 40, 45)
        out, mask, report = edit_photo(x, "make the left red region green")
        self.assertEqual(report["pixels"], 70)
        self.assertTrue(mask[1, 4])
        np.testing.assert_array_equal(out[1, 5].astype(int) - out[1, 4], [15] * 3)
        self.assertEqual(report["target"], "green")

    def test_fail_closed(self):
        for request in [
            "red to green",
            "recolor green to orange",
            "make the bird blue",
            "make the left red bird blue",
            "make red and yellow blue",
            "turn red into red",
            "make the top red on the left blue",
            "do not change red to green",
        ]:
            with self.subTest(request=request), self.assertRaises(EditRefused):
                edit_photo(self.photo, request)
        with self.assertRaises(EditRefused):
            edit_photo(np.full_like(self.photo, [180, 30, 20]), "red to green")

    def test_unique_component(self):
        x = self.photo.copy()
        x[14:18, 17:26] = (240, 225, 31)
        out, mask, _ = edit_photo(x, "yellow to purple")
        self.assertEqual(mask.sum(), 36)
        np.testing.assert_array_equal(x[~mask], out[~mask])
        with self.assertRaises(EditRefused):
            edit_photo(x, "left yellow to purple")

    def test_diagonal_contact(self):
        x = np.zeros((12, 12, 3), np.uint8)
        x[1:6, 1:6] = (240, 35, 16)
        x[6:11, 6:11] = (240, 35, 16)
        with self.assertRaises(EditRefused):
            edit_photo(x, "red to green")
