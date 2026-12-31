"""Synthetic decoder comparisons, independent of the learned book and corpus."""

import json
import unittest

import numpy as np

import codec
from branches.decoder import _cells, compare, report


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.book = codec.manual()
        self.rgb = np.random.default_rng(7).integers(
            256, size=(5, 12, 20, 3), dtype=np.uint8
        )

    def test_baseline_and_cellwise_non_regression(self):
        code = codec.encode(self.rgb, self.book)
        actual = compare(self.rgb, self.book)
        expected = np.rint(codec.render(code, self.book)).astype(np.uint8)
        np.testing.assert_array_equal(actual["baseline"], expected)

        def loss(image):
            return (_cells(image.astype(float) - self.rgb) ** 2).sum(axis=(1, 2))

        for name in ("refined", "two_slot"):
            self.assertTrue((loss(actual[name]) <= loss(expected)).all())
            self.assertTrue((loss(actual[name]) < loss(expected)).any())

    def test_preclip_optimality_by_exhaustive_search(self):
        cell = self.rgb[:1, :4, :4]
        code = codec.encode(cell, self.book)[0, 0, 0]
        mean = codec.dc(cell).reshape(3)
        dc_error = (codec.rgb(np.arange(32))[:, None] - mean) ** 2
        np.testing.assert_array_equal(code[:3], dc_error.argmin(axis=0))
        centered = cell.reshape(16, 3) - mean
        atoms = self.book[:, None, :] * codec.GAIN[None, :, None]
        errors = ((atoms[..., None] - centered) ** 2).mean(axis=(2, 3), dtype=float)
        self.assertAlmostEqual(errors[code[3], code[4]], errors.min(), places=5)

    def test_gray_and_color_are_distinct(self):
        # RGB5 level 14 decodes to 115 after rounding.
        color = np.full((1, 8, 8, 3), 115, dtype=np.uint8)
        color[:, ::2] = (165, 65, 115)
        color[:, 1::2] = (65, 165, 115)
        result = compare(color, self.book)
        np.testing.assert_array_equal(result["color_oracle"], color)
        for name in ("baseline", "gray_oracle", "two_slot"):
            np.testing.assert_array_equal(result[name], 115)
        gray = np.repeat(self.rgb[..., :1], 3, axis=-1)
        result = compare(gray, self.book)
        np.testing.assert_array_equal(result["color_oracle"], result["baseline"])

    def test_report(self):
        rgb = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        rgb[1] = 2
        result = report([34, 67], rgb, self.book)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["per_image"][0][:4], [34, None, 0.0, 1.0])
        self.assertEqual(result["per_image"][1][0], 67)
        self.assertEqual(len(result["per_image_columns"]), len(result["per_image"][0]))
        base = result["overall"]["baseline"]
        self.assertAlmostEqual(base["psnr_db"], 10 * np.log10(255**2 / 2), places=5)
        self.assertEqual(base["mae"], 1.0)
        self.assertAlmostEqual(
            base["luma_ssim"], (1 + 2.55**2 / (4 + 2.55**2)) / 2, places=6
        )
        with self.assertRaises(ValueError):
            report([34, 67], rgb, self.book * 2)
