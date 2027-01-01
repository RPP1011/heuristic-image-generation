"""Exercise local body evidence and support without any source photographs."""

import unittest

import numpy as np

from . import stroll_shape as st


def body(x=40, top=18, height=38):
    row = np.zeros(20)
    row[[1, 2, 3, 4, 8, 9, 19]] = [0.8, x, top, height, 3.5, 0.5, 0.5]
    return row


class StrollTest(unittest.TestCase):
    def chosen(self, *candidates, rows=(), balls=()):
        return {j for _, j in st.select(np.array(candidates), rows, [160, 120], balls)}

    def test_pair_requires_independent_aligned_windows(self):
        self.assertEqual(self.chosen(body(), body(68)), {0, 1})
        for second in [body(), body(68, 55), body(68, 18, 14), body(68, 18, 80)]:
            self.assertFalse(self.chosen(body(), second))
        for k in (9, 19):
            weak = body(68)
            weak[k] = -2
            self.assertFalse(self.chosen(body(), weak))

    def test_an_earlier_person_does_not_create_an_unmeasured_neighbor(self):
        outline = np.array([[84, 18], [94, 18], [94, 56], [84, 56]])
        rows = [({"role": "person"}, outline, "test")]
        self.assertFalse(self.chosen(rows=rows))
        self.assertFalse(self.chosen(body(), rows=rows))
        adjacent = body(68)
        adjacent[9] = -0.5
        self.assertFalse(self.chosen(body(), adjacent))
        self.assertEqual(self.chosen(body(), adjacent, rows=rows), {0, 1})
        self.assertFalse(
            self.chosen(body(), adjacent, rows=[({"role": "chair"}, outline, "test")])
        )

    def test_ball_requires_strong_local_shape(self):
        balls = [(64, 24)]
        self.assertEqual(self.chosen(body(), balls=balls), {0})
        self.assertFalse(self.chosen(body(), balls=[(120, 24), (43, 25), (64, 80)]))
        weak = body()
        weak[1] = 0.4
        self.assertFalse(self.chosen(weak, balls=balls))
        self.assertFalse(self.chosen(body(height=80), balls=balls))

    def test_flat_fields(self):
        for shape in [(120, 160), (20, 20)]:
            rgb = np.full((*shape, 3), 127, dtype="u1")
            self.assertFalse(st.detect(rgb, shape, [], np.array(shape[::-1]), []))
