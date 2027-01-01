"""Test genuine extra detections, protective ordering and diagnostic controls."""

import unittest

import numpy as np

from . import gait_shape, recall_shape, upright_field


def offer(x, vote=1.0):
    parts = gait_shape.outline((100, 120), [4, x, 18, 9], [6.5, 2.32, 0])
    return vote, parts, {}


def rect(name, x, t, r, b):
    return ({"role": name}, np.array([[x, t], [r, t], [r, b], [x, b]]), "test")


class RecallTests(unittest.TestCase):
    size = np.array([120, 100])
    shape = (100, 120)

    def insert(self, rows, options, **kw):
        return recall_shape.insert(rows, self.size, self.shape, options, **kw)

    def test_independent_candidates_keep_separate_heads(self):
        result = self.insert([], [offer(32), offer(33), offer(85)], trace=True)
        self.assertEqual([p.get("parent") for p, _, _ in result], [None, 0, None, 2])
        self.assertEqual(result[0][2]["rule"], recall_shape.RULE)
        self.assertIs(self.insert(result, [offer(32)]), result)

    def test_separate_legs_keep_their_parent(self):
        weight, parts, info = offer(60)
        leg = np.array([[0.46, 0.72], [0.5, 0.72], [0.5, 0.88], [0.46, 0.88]])
        parts.extend([("leg", leg), ("leg", leg + [0.05, 0])])
        rows = self.insert([], [(weight, parts, info)])
        self.assertEqual([a.get("parent") for a, _, _ in rows], [None, 0, 0, 0])

    def test_head_and_torso_must_both_be_visible(self):
        for rows in [[rect("tv", 14, 10, 49, 28)], [rect("boat", 15, 28, 48, 80)]]:
            self.assertIs(self.insert(rows, [offer(32)]), rows)
            changed = self.insert(rows, [offer(85)])
            self.assertEqual(changed[2][0], rows[0][0])
            np.testing.assert_array_equal(changed[2][1], rows[0][1])

    def test_threshold_and_background(self):
        background = [rect("wall", 0, 0, 120, 100)]
        self.assertIs(self.insert(background, [offer(60, -3)]), background)
        result = self.insert(background, [offer(60, -0.2)])
        self.assertEqual(result[2][0]["parent"], 1)
        self.assertIs(
            self.insert(background, [offer(60, -0.2)], minimum=0.5), background
        )

    def test_neighbor_boost_requires_real_anchor(self):
        empty = np.empty((0, 4))
        p = np.array([[4.2, 66, 18, 9]])
        v = [[1.3, 6.4, 2.3, 0]]

        def run(rows):
            return list(
                recall_shape.compare(
                    rows, self.size, self.shape, self.shape, p, v, [1.8], empty, []
                )
            )

        (one,) = run([])
        (two,) = run(self.insert([], [offer(32)]))
        self.assertFalse(one[3]["compatible_head"])
        self.assertTrue(two[3]["compatible_head"])
        self.assertGreater(two[0], one[0])
        self.assertFalse(run(self.insert([], [offer(66)])))

    def test_weak_body_probe_is_polarity_independent(self):
        a = np.zeros((100, 120, 3), "u1")
        a[32:90, 36:52] = 255
        proposals = [[0.7, 44, 22, 70], [0.85, 86, 22, 70]]
        names, x = upright_field.describe(a, self.shape, proposals)
        self.assertEqual(len(names), 83)
        _, other = upright_field.describe(255 - a, self.shape, proposals)
        np.testing.assert_allclose(x, other, atol=1e-5)
        rules = {"base": 1.0, "trees": [[0, 0.8, 0.1, -0.3], [1, -3, -1, 0.2]]}
        np.testing.assert_allclose(upright_field.evaluate(x, rules), [1.3, 0.9])
