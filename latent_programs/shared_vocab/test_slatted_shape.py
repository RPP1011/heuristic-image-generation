import unittest

import numpy as np

from .slatted_shape import refine


class TestCabinets(unittest.TestCase):
    def setUp(self):
        self.a = a = np.full((112, 152), 160, np.uint8)
        a[:, 39:42] = 35
        a[:, 110:113] = 35
        a[:, 76:77] = 125
        a[10:12, 40:111] = 55
        a[95:98, 40:111] = 55
        a[65:68, 71:74] = 35
        a[65:68, 79:82] = 35

    def test_nested_pair(self):
        rows = refine([], (304, 224), self.a, None, trace=True)
        self.assertEqual(
            [p["role"] for p, _, _ in rows], ["cabinet_door", "door_knob"] * 2
        )
        for j in (1, 3):
            part, q, evidence = rows[j]
            self.assertEqual(part["parent"], j - 1)
            self.assertEqual(len(evidence["upright_support"]), 3)
            np.testing.assert_allclose(q.mean(0), [145 if j == 1 else 161, 133], atol=2)
        self.assertIs(refine(rows, (304, 224), self.a, None), rows)

    def test_crossbar(self):
        rows = []
        self.a[66, 75:78] = 20
        self.assertIs(refine(rows, (152, 112), self.a, None), rows)

    def test_missing_seam(self):
        rows = []
        self.a[:, 76] = 160
        self.assertIs(refine(rows, (152, 112), self.a, None), rows)
