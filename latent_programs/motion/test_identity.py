"""Controlled synthetic retrieval, ties, correspondences and masking."""

import json
import unittest

import cv2
import numpy as np

from motion.identity import decision, descriptors, evaluate, match, windows


class IdentityTests(unittest.TestCase):
    def test_tie_credit_and_impostor(self):
        result = decision(np.array([1.0, 0.0, 1.0]), 2)
        self.assertEqual(result["credit"], 0.5)
        self.assertIsNone(result["winner"])
        self.assertEqual(result["rival"], 0)
        self.assertEqual(decision(np.zeros(4), 0)["credit"], 0.25)
        self.assertEqual(decision(np.array([0.0, 1.0, 1.0]), 0)["credit"], 0)

    def test_detail_layout_color_control(self):
        grid = np.zeros((2, 32, 32, 5), np.uint8)
        grid[0, 5, 5, 4] = 5
        grid[1, 20, 20, 4] = 5
        book = np.tile(np.arange(16, dtype=np.float32), (256, 1))
        color, detail = descriptors(grid, book, windows()["center"])
        np.testing.assert_allclose(color[0], color[1])
        self.assertEqual(detail[0] @ detail[1], 0)
        self.assertAlmostEqual(detail[0] @ detail[0], 1)
        _, outer = descriptors(grid, book, windows()["rim"])
        self.assertFalse(outer.any())

    def test_local_geometry(self):
        pts = np.array(
            [[0, 0], [40, 0], [5, 10], [10, 15], [50, 12], [9, 35]], np.float32
        )
        desc = np.eye(6, dtype=np.float32)
        good = pts + np.array([7, 2], np.float32)
        good[-1] = [80, 105]
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.assertEqual(match((pts, desc), (good, desc), matcher), 5)
        self.assertEqual(match((pts, desc), (good[:3], desc[:3]), matcher), 0)
        self.assertEqual(match((pts, desc), (np.empty((0, 2)), None), matcher), 0)

    def test_cyclic_retrieval_and_background(self):
        # All 12 views have identity-specific centers but identical borders.
        images = np.zeros((3, 12, 128, 128, 3), np.uint8)
        for i in range(3):
            images[i, :, 16:112, 16:112, i] = 240
        book = np.zeros((1, 16), np.float32)
        angles = np.arange(12) * np.pi / 6
        rotations = np.tile(np.eye(3), (3, 12, 1, 1))
        rotations[:, :, 0, 0] = rotations[:, :, 2, 2] = np.cos(angles)
        rotations[:, :, 0, 2] = np.sin(angles)
        rotations[:, :, 2, 0] = -np.sin(angles)
        report = evaluate(
            images, ["one", "two", "three"], book, ["a", "a", "b"], rotations
        )
        for offset, percentiles in report["forward_angle_p10_median_p90_deg"].items():
            np.testing.assert_allclose(percentiles, 30 * int(offset), atol=1e-5)
        self.assertEqual(report["chance"], 1 / 3)
        self.assertEqual(report["same_class_chance"], 0.5)
        self.assertEqual(report["same_class_queries_per_offset"], 24)
        self.assertEqual(report["class_counts"], {"a": 2, "b": 1})
        for offset in ("1", "3", "6"):
            center = report["summary"]["center"][offset]
            rim = report["summary"]["rim"][offset]
            self.assertEqual(center["color"]["accuracy"], 1)
            self.assertEqual(center["color"]["same_class_accuracy"], 1)
            self.assertAlmostEqual(rim["color"]["accuracy"], 1 / 3)
            self.assertEqual(rim["sift"]["queries_with_any_evidence"], 0)
            self.assertEqual(rim["sift"]["tied_queries"], 36)
        self.assertEqual(len(report["queries"]), 3 * 3 * 12 * 3)
        for r in report["queries"]:
            self.assertEqual(r["gallery"], (r["query"] + r["offset"]) % 12)
        json.dumps(report, allow_nan=False)

    def test_no_duplicate_sequences(self):
        with self.assertRaises(ValueError):
            evaluate(np.empty((2, 12, 128, 128, 3), np.uint8), ["a", "a"], None)


if __name__ == "__main__":
    unittest.main()
