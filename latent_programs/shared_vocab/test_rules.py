"""Rules must localize a label without reading a classifier, label list or room guide."""

import unittest

import numpy as np

from vocab_evidence import summarize

from .room_rules import folds, wristband


class RuleTest(unittest.TestCase):
    def test_global_support(self):
        latent = {
            "instances": [{"concept": "cat"}, {"concept": "dog"}],
            "structure": {
                "pieces": [
                    {"role": "person"},
                    {"role": "forearm", "parent": 0},
                    {"role": "wristband", "parent": 1},
                ]
            },
        }
        source = {
            "size": [12, 10],
            "content_box": [1, 0, 11, 10],
            "measurements": {
                "/instances/0": {"box": [1, 0, 3, 2]},
                "/instances/1": {"box": [0, 0, 12, 10], "unverified": True},
                "/structure/pieces/0": {"spans": [[2, 1, 11]]},
                "/structure/pieces/1": {"spans": [[3, 1, 7]]},
                "/structure/pieces/2": {"spans": [[4, 2, 4]], "uncertain": True},
            },
        }
        summary = summarize(latent, source)
        self.assertEqual(
            summary["top_five"],
            {"person": 0.18, "forearm": 0.08, "cat": 0.04, "wristband": 0.02},
        )
        self.assertTrue(summary["labels"]["wristband"]["uncertain"])
        self.assertFalse(summary["used_for_placement"])
        self.assertEqual(len(summary["labels"]["person"]["paths"]), 3)

    def test_support_requires_transverse_contact(self):
        def strip(x, y, w, h):
            return np.column_stack(np.where(np.ones((h, w))))[:, ::-1] + [x, y]

        arm = strip(20, 33, 40, 14)
        fingers = strip(65, 34, 17, 12)
        image = np.zeros((80, 110, 3), "u1")
        for p in (arm, fingers):
            image[tuple(p[:, ::-1].T)] = [120, 70, 35]

        def check(p):
            sample = image.copy()
            sample[tuple(p[:, ::-1].T)] = 210
            return wristband(
                sample,
                arm,
                fingers,
                np.array([60.0, 40.0]),
                np.array([1.0, 0.0]),
                14,
                {},
            )

        self.assertIsNotNone(check(strip(61, 34, 3, 12)))
        self.assertIsNone(check(strip(55, 40, 12, 3)))
        self.assertIsNone(check(strip(71, 34, 3, 12)))

    def test_folds_and_negative_controls(self):
        gray = np.full((240, 320), 100, "u1")
        for x in (44, 202):
            for y in range(x, x + 45, 8):
                gray[:134, y : y + 4] = 140
        self.assertFalse(list(folds(gray)))
        gray[:130, 89:202] = 245
        self.assertEqual(len(list(folds(gray))), 2)
