"""Synthetic codec-only diagnostics, no downloaded images or fitted book."""

import unittest

import numpy as np

import codec
from branches.stability import measure, summarize


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.book = codec.dct()
        self.images = np.random.default_rng(17).integers(
            0, 256, size=(3, 32, 32, 3), dtype=np.uint8
        )

    def test_each_path_compares_its_own_untouched_controls(self):
        # A saturated two-color step forces genuine clipping drift outside.
        self.images[:, :4, :4] = 0
        self.images[:, :2, :4, :2] = 255
        before = self.images.copy()
        report = measure(self.images, self.book)
        np.testing.assert_array_equal(before, self.images)
        for case, stats in report.items():
            with self.subTest(case=case):
                np.testing.assert_array_equal(stats["direct_spill"], 0)
                np.testing.assert_array_equal(stats["roundtrip_spill"], 0)
                np.testing.assert_array_equal(stats["signed_undo_exact"], 1)
                np.testing.assert_array_equal(stats["signed_undo_mae"], 0)
                np.testing.assert_array_equal(
                    stats["outside_drift_mae"], report["none"]["outside_drift_mae"]
                )
                self.assertTrue(
                    (stats["effective_match"] >= stats["exact_match"]).all()
                )
        self.assertGreater(report["none"]["outside_drift_mae"].sum(), 0)
        self.assertGreater(report["detail"]["direct_change_mae"].sum(), 0)
        self.assertEqual(report["none"]["direct_change_mae"].sum(), 0)

    def test_inactive_and_color_saturation(self):
        white = np.full_like(self.images, 255)
        result = measure(white, self.book)
        for stats in result.values():
            s = summarize(stats)
            self.assertEqual(s["active_cells"], 0)
            self.assertEqual(s["inactive_cells"], 48)
            self.assertIsNone(s["active_pattern_match"])
            self.assertEqual(s["effective_match"], 1)
        self.assertEqual(summarize(result["detail"])["direct_change_mae"], 0)
        color = summarize(result["color"])
        self.assertEqual(color["clamped_cells"], 1)
        self.assertEqual(color["signed_undo_exact"], 1)
        self.assertEqual(color["latent_undo_exact"], 0)
        self.assertGreater(color["rgb_undo_mae"], 0)

    def test_reversible_unsaturated_state(self):
        middle = np.full_like(self.images, 120)
        color = summarize(measure(middle, self.book)["color"])
        self.assertEqual(color["clamped_cells"], 0)
        self.assertEqual(color["rgb5_match"], 1)
        self.assertEqual(color["latent_undo_exact"], 1)
        self.assertEqual(color["rgb_undo_mae"], 0)

    def test_weighted_pattern_counts(self):
        images = self.images.copy()
        images[0] = 255
        stats = measure(images, self.book)["none"]
        self.assertEqual(stats["active_cells"][0], 0)
        s = summarize(stats)
        self.assertAlmostEqual(
            s["active_pattern_match"],
            stats["active_pattern_hits"].sum() / stats["active_cells"].sum(),
        )
