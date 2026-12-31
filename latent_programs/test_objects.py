import unittest

import numpy as np

from objects import audit, leaves, render, streams


class ObjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codes = streams()
        cls.out = {k: render(bits) for k, bits in cls.codes.items()}

    def test_programs(self):
        self.assertEqual(len(self.codes), 14)
        for bits in self.codes.values():
            self.assertFalse(set(bits) - {"0", "1"})
            self.assertEqual(sum(r[2] ** 2 for r in leaves(bits)), 128**2)

    def test_ids_alone(self):
        bits = self.codes["IDs only"]
        self.assertEqual(audit(bits)["patterns"], 22)
        ablated = list(bits)
        for _, _, size, start, color, pairs in leaves(bits):
            self.assertEqual(
                (size, color, tuple(g for _, g in pairs)), (4, (1, 4, 7), (13, 13))
            )
            for i in range(2):
                off = start + 15 + i * 12 + 8
                ablated[off : off + 4] = "0000"
        self.assertEqual(
            np.unique(render("".join(ablated)).reshape(-1, 3), axis=0).shape, (1, 3)
        )
        self.assertGreater(self.out["IDs only"].std(), 50)

    def test_composable(self):
        base = self.out["Camera"].astype(int)
        changes = [self.out[f"Camera {i}"] - base for i in (1, 2, 4)]
        masks = [(c != 0).any(-1) for c in changes]
        self.assertTrue(all(mask.any() for mask in masks))
        self.assertEqual(sum(masks).max(), 1)
        for i in range(1, 8):
            expect = base + sum(c for j, c in enumerate(changes) if i & (1 << j))
            np.testing.assert_array_equal(expect, self.out[f"Camera {i}"])

    def test_parts(self):
        for name in ("Bus", "Truck"):
            for x in [8, 24]:
                area = np.s_[76:100, 4 * x - 12 : 4 * x + 12]
                np.testing.assert_array_equal(
                    self.out["Taxi"][area], self.out[name][area]
                )
