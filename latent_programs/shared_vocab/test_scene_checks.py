"""Paired controls for figure refinement and conflicts between objects."""

import unittest
from unittest.mock import patch

import numpy as np

from . import company_shape, gait_shape, torso_fit
from .shape_search import insert_families

SIZE = np.array([160, 120])
SHAPE = (120, 160)


def fixture(bottom=6.2, width=1.8):
    body, head = gait_shape.outline(SHAPE, [4, 80, 20, 12], [bottom, width, 0])
    return [
        ({"role": "person", "form": "fabric"}, body[1] * SIZE, "old"),
        ({"role": "person_head", "form": "skin", "parent": 0}, head[1] * SIZE, "head"),
    ]


class SceneTests(unittest.TestCase):
    def test_preserve_anchors_and_abstain(self):
        rows = fixture()
        image = np.zeros((*SHAPE, 3), "u1")
        self.assertIs(torso_fit.fit(rows, SIZE, SHAPE, image), rows)
        image[26:96, 65:95] = 210
        for other in (fixture(width=2.7), fixture(bottom=3), rows[:1]):
            self.assertIs(torso_fit.fit(other, SIZE, SHAPE, image), other)
        out = torso_fit.fit(rows, SIZE, SHAPE, image)
        self.assertIs(out[1], rows[1])
        v, u = out[0][1], rows[0][1]
        np.testing.assert_allclose(v[:, 1], u[:, 1])
        np.testing.assert_allclose(v[[0, -1]], u[[0, -1]])
        self.assertLess(abs(v[2, 0] - 65), abs(u[2, 0] - 65))
        self.assertLess(abs(v[-3, 0] - 95), abs(u[-3, 0] - 95))

    def test_no_reuse_of_a_head_or_support_from_an_unaccepted_peak(self):
        rows = fixture()
        here = [80, 20, 12, 3, 4, 6.2, 1.8, 0]
        near = [118, *here[1:]]
        self.assertEqual(list(company_shape.candidates(rows, SIZE, SHAPE, [here])), [])
        self.assertTrue(
            company_shape.covered(
                rows, SIZE, gait_shape.outline(SHAPE, [4, 85, 20, 12], [6.2, 1.8, 0])
            )
        )
        self.assertEqual(
            [c[-1] for c in company_shape.candidates([], SIZE, SHAPE, [here, near])],
            [0, 0],
        )
        image = np.zeros((*SHAPE, 3), "u1")
        with patch("shared_vocab.census_shape.stance", return_value=-1):
            self.assertFalse(company_shape.detect(image, SHAPE, rows, SIZE, [near]))
        with patch("shared_vocab.census_shape.stance", return_value=1):
            found = company_shape.detect(image, SHAPE, rows, SIZE, [near])
        self.assertEqual(len(found), 1)
        self.assertGreater(found[0][-1]["neighbor_bonus"], 0)
        self.assertEqual(len(company_shape.insert(rows, SIZE, found)), 4)

    def test_shared_rim_and_foreground_ownership(self):
        box = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        rim = box * 0.2 + 0.1
        bowl = [(4.0, [("bowl", rim)], "rim", {})]
        for name in ("plate", "cup"):
            rows = [({"role": name, "form": "panel"}, rim * SIZE, "other vessel")]
            self.assertIs(insert_families(rows, SIZE, bowl), rows)
            other = [(4.0, [("bowl", rim + 0.5)], "another rim", {})]
            self.assertEqual(len(insert_families(rows, SIZE, other)), 2)
        lights = [
            (
                4.0,
                [("traffic_light", rim), ("signal_lens", box * 0.04 + 0.15)],
                "light",
                {},
            )
        ]
        for scale, owner in [(1.0, 1), (0.4, 0)]:
            rows = [({"form": "panel"}, box * SIZE * scale, "surface")]
            parts = insert_families(rows, SIZE, lights)
            self.assertEqual(parts[owner][0]["role"], "traffic_light")
            self.assertEqual(parts[owner + 1][0]["parent"], owner)
