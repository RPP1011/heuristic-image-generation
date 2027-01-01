"""Separate geometry tests from label scores."""

import unittest

import cv2
import numpy as np

from .audit_outlines import experiments
from .coverage_study import latent
from .outline_search import propose
from .replay_labels import project
from .review_parts import mask
from .structural_study import rectangle


class OutlineSearchTest(unittest.TestCase):
    def test_boundaries_keep_their_location_when_contrast_reverses(self):
        a = np.zeros((100, 160), "u1")
        cv2.rectangle(a, (12, 15), (45, 63), 195, -1)
        cv2.circle(a, (120, 30), 19, 220, -1)
        for gray in (a, 255 - a):
            paths = propose(gray)
            self.assertGreaterEqual(len(paths), 2)
            self.assertEqual(len(propose(gray, limit=1)), 1)
            self.assertTrue(all(3 <= len(p) <= 12 for _, _, p in paths))
            scene = latent(
                [160, 100],
                [({"form": "panel"}, p, "test") for _, _, p in paths],
                "test",
            )
            pieces = project(scene, [160, 100])
            self.assertFalse(any("role" in piece for piece, _, _ in pieces))
            shapes = [mask([160, 100], q) for _, q, _ in pieces]
            targets = []
            for target in (a == 195, a == 220):
                targets.append((rectangle(target), target))
            results = experiments(shapes, targets)
            self.assertEqual(len(results["aligned_mask"]), 2)
            self.assertEqual(results["half_turn_mask"], [])

    def test_one_candidate_cannot_claim_two_instances(self):
        m = np.zeros((90, 80), bool)
        m[10:40, 25:45] = True
        targets = [(rectangle(m), m)] * 2
        scored = experiments([m], targets)
        self.assertEqual(len(scored["aligned_mask"]), 1)
        self.assertEqual(len(scored["aligned_box"]), 1)
        self.assertFalse(experiments([], targets)["aligned_mask"])

    def test_no_contrast_and_bounds(self):
        self.assertEqual(propose(np.full((105, 160), 57, "u1")), [])
        with self.assertRaises(ValueError):
            propose(np.zeros((512, 512), "u1"))
