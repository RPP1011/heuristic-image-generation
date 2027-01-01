"""Controls for rechecking a group before accepting any new member."""

import unittest
from unittest.mock import patch

import numpy as np

from . import witness_shape as ws


class WitnessTests(unittest.TestCase):
    def test_same_site_counts_once(self):
        target = [55, 20, 60]
        earlier = [[20, 21, 60]]
        repeated = [[24, 23, 59], [20, 20, 65]]
        self.assertEqual(ws.support(target, earlier, repeated), (1, 1))
        self.assertEqual(ws.support(target, earlier, [*repeated, [92, 20, 58]]), (2, 1))

    def test_incompatible_scales_and_levels(self):
        target = np.array([55, 20, 60])
        group = np.array([[15, 21, 22], [85, 62, 59], [55, 19, 57]])
        for factor in [0.5, 1, 4]:
            self.assertEqual(ws.support(target * factor, group * factor, []), (0, 0))

    def test_no_anchor_requires_an_independent_vote(self):
        image = np.zeros((120, 160, 3), "u1")
        windows = np.zeros((3, 20))
        windows[:, 2:5] = [[43, 19, 72], [80, 19, 72], [115, 20, 70]]
        windows[:, 16:19] = [[43, 25, 10], [80, 25, 10], [115, 26, 10]]
        size = np.array([160, 120])
        args = image, image.shape[:2], [], size, windows
        with patch.object(ws.stroll_shape, "score", return_value=np.array([3, 3, 2])):
            with patch.object(ws, "check", return_value=-0.1):
                self.assertEqual(ws.detect(*args), [])
            with patch.object(ws, "check", return_value=0.1):
                detected = ws.detect(*args)
                self.assertEqual(len(detected), 2)
                scene = ws.insert([], size, detected, trace=True)
                parents = [
                    a["parent"] for a, _, _ in scene if a["role"] == "person_head"
                ]
                self.assertEqual(len(set(parents)), 2)
                for index in parents:
                    self.assertEqual(scene[index][0]["role"], "person")
                    self.assertEqual(scene[index][2]["witnesses"], 2)

    def test_scenery_is_optional_and_stops_at_a_foreground_claim(self):
        rows = [
            ({"form": "panel"}, None, None),
            ({"role": "canopy"}, None, None),
            ({"role": "chair"}, None, None),
        ]
        self.assertEqual(ws.gait_shape.insertion_index(rows), 0)
        self.assertEqual(ws.gait_shape.insertion_index(rows, scenery=True), 2)
