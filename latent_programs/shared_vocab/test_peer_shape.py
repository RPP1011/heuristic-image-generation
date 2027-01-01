"""Counterfactuals for alignment, occlusion and subsequent latent edits."""

import unittest
from unittest.mock import patch

import numpy as np

from . import peer_shape, scene_checks

SIZE = np.array([160, 120])
SHAPE = (120, 160)


def person(x):
    def rect(w, y, b):
        return np.array([[x - w, y], [x + w, y], [x + w, b], [x - w, b]], float) / SIZE

    return [("person", rect(8, 32, 80)), ("person_head", rect(4, 22, 32))]


def initial():
    return peer_shape.insert([], SIZE, [(1, person(x), {}) for x in (35, 120)])


def row(xs):
    windows = np.zeros((len(xs), 20))
    windows[:, 2] = xs
    windows[:, 3:5] = [22, 58]
    return windows


class PeerTest(unittest.TestCase):
    def test_distinct_contiguous_scales(self):
        scores = np.ones(4)
        for xs, ok in [
            ([24, 55, 94, 127], True),
            ([24, 55, 94, 95], False),
            ([24, 55, 80, 150], False),
        ]:
            a = row(xs)
            for scale in (1, 2):
                self.assertEqual(peer_shape.alignment(a * scale, scores, 1), ok)
        a = row([24, 55, 94, 127])
        self.assertFalse(peer_shape.alignment(a, scores, 0))
        a[0, 7] = 1
        self.assertTrue(peer_shape.alignment(a, scores, 0))
        a[-1, 4] *= 0.25
        self.assertFalse(peer_shape.alignment(a, scores, 1))

    def test_head_must_belong_to_anchor(self):
        earlier = initial()
        anchors = peer_shape.anchors(earlier, SIZE, SHAPE)
        self.assertEqual(len(anchors), 2)
        self.assertLess(peer_shape.deviation((78, 22, 58), anchors), 0.1)
        self.assertGreater(peer_shape.deviation((78, 22, 12), anchors), 0.65)
        for item, _, _ in earlier:
            item.pop("parent", None)
        self.assertFalse(peer_shape.anchors(earlier, SIZE, SHAPE))

    def test_neighboring_people_cannot_create_another(self):
        earlier = initial()
        image = np.zeros((*SHAPE, 3), "u1")
        self.assertFalse(peer_shape.detect(image, SHAPE, earlier, SIZE, []))
        self.assertEqual(peer_shape.flank_support(image, person(76)), (0, 0))
        a = row([76])
        a[:, [1, 5, 7, 8]] = 3
        with patch.object(peer_shape.stroll_shape, "parts", return_value=person(76)):
            self.assertFalse(peer_shape.detect(image, SHAPE, earlier, SIZE, a))
            image[32:81, 68:85] = 240
            image[22:33, 72:81] = 240
            self.assertTrue(peer_shape.detect(image, SHAPE, earlier, SIZE, a))
            self.assertFalse(peer_shape.detect(image, SHAPE, earlier[:2], SIZE, a))

    def test_ownership_of_occluding_geometry(self):
        earlier = initial()
        self.assertTrue(peer_shape.unobstructed(earlier, SIZE, SHAPE, person(75)))
        self.assertFalse(peer_shape.unobstructed(earlier, SIZE, SHAPE, person(35)))
        block = person(75)[0][1] * SIZE
        for role, ok in [("wall", True), ("chair", False)]:
            rows = [({"role": role}, block, "existing")] + earlier
            self.assertEqual(peer_shape.unobstructed(rows, SIZE, SHAPE, person(75)), ok)

    def test_commit_keeps_each_head_on_its_owner(self):
        earlier = initial()
        found = [(4, person(76), {}), (2, person(76), {})]
        result = scene_checks.finish(
            earlier, SIZE, np.zeros(SHAPE, "u1"), found, [], trace=True
        )
        self.assertEqual(len(result), 6)
        self.assertEqual(len(earlier), 4)
        self.assertEqual(result[0][2]["rule"], peer_shape.RULE)
        for j in [0, 2, 4]:
            self.assertEqual(result[j + 1][0]["parent"], j)
            self.assertAlmostEqual(
                result[j + 1][1][:, 0].mean(), result[j][1][:, 0].mean()
            )
