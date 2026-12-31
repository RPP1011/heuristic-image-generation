"""Synthetic tests for independent camera corroboration."""

import json
import unittest

import numpy as np

from . import veto
from .view3d import Camera


class VetoTests(unittest.TestCase):
    def setUp(self):
        cam = Camera(
            np.eye(3), np.zeros(3), np.array([90, 90]), np.array([63.5, 63.5]), 0
        )
        self.args = (np.array([0.0, 0.0, 2.0]), 2.0, [cam] * 8, cam, "!808080/64")

    def test_one_source_cannot_veto(self):
        rows = np.array([[128, 128, 105, 0, 0, 31]] * 12, np.uint8)
        self.assertEqual(veto.predict(rows, *self.args)[0], 0)
        rows[0, -1] = 63
        score, trace = veto.predict(rows, *self.args)
        self.assertGreater(score, 0.5)
        self.assertGreater(trace["gap"], 0.1)
        json.dumps(trace, allow_nan=False)

    def test_wrong_depth_or_empty(self):
        for z in (128, 150):
            points = np.array(
                [[128, 128, z, 0, 0, 31], [128, 128, z, 0, 0, 63]], np.uint8
            )
            self.assertLess(veto.predict(points, *self.args)[0], 0.5)
        outside = np.array([[2, 2, 20, 0, 0, 31]], np.uint8)
        self.assertEqual(veto.predict(outside, *self.args)[0], 0.0)
        self.assertEqual(veto.predict(outside, *self.args[:-1], "!ffff01/64")[0], 1.0)

    def test_agreement_requires_same_depth(self):
        cloud = np.array(
            [[128, 128, 100, 0, 0, 31], [128, 128, 119, 0, 0, 63]], np.uint8
        )
        self.assertEqual(veto.predict(cloud, *self.args)[0], 0)

    def test_score_invariant_to_rgb_and_order(self):
        cloud = np.array(
            [
                [128, 128, 110, 0, 0, 31],
                [128, 128, 112, 0, 0, 63],
                [128, 128, 127, 0, 0, 95],
            ],
            np.uint8,
        )
        a, _ = veto.predict(cloud, *self.args)
        cloud[:, 3:5] = [127, 255]
        b, _ = veto.predict(cloud[::-1], *self.args)
        self.assertAlmostEqual(a, b)

    def test_macro_cut_and_ties(self):
        report = veto.compare(
            [0, 0, 1, 1, 1, 1],
            [True, False, True, True, True, False],
            [0.1, 0.1, 0.4, 0.5, 0.6, 0.9],
            recall=0.4,
        )
        self.assertAlmostEqual(report["cutoff"], 0.1)
        self.assertAlmostEqual(report["recall"], 0.5)
        self.assertAlmostEqual(report["reject"], 0.5)
        self.assertAlmostEqual(report["auc"], 0.75)
