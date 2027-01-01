"""Check the physical interpretation of local edge features and the two probes."""

import unittest

import numpy as np

from . import branch_detector as bd
from .branch_probe import encode
from .edge_layout import layout


class EdgeLayoutTests(unittest.TestCase):
    def test_unsigned_and_local(self):
        vertical = np.zeros((64, 64), "u1")
        vertical[:, 8:] = 255
        q = [[0, 0, 64, 64]]
        f = layout(vertical, q)
        inverse = layout(255 - vertical, q)
        other = layout(vertical[:, ::-1], q)
        self.assertEqual(len(f), 80)
        for name, v in f.items():
            np.testing.assert_allclose(v, inverse[name])
        self.assertGreater(f["row1_col1_vertical"][0], 0.5)
        self.assertEqual(f["row1_col4_vertical"][0], 0)
        self.assertEqual(other["row1_col1_vertical"][0], 0)
        self.assertGreater(other["row1_col4_vertical"][0], 0.5)
        self.assertEqual(f["row1_col1_horizontal"][0], 0)
        self.assertGreater(layout(vertical.T, q)["row1_col1_horizontal"][0], 0.5)

    def test_diagonal_sign(self):
        g = np.tri(64, dtype="u1") * 255
        a = layout(g, [[0, 0, 64, 64]])
        b = layout(g[:, ::-1], [[0, 0, 64, 64]])
        self.assertGreater(a["row2_col2_falling"][0], 0.5)
        self.assertGreater(b["row2_col3_rising"][0], 0.5)

    def test_rectangle_limits(self):
        g = np.zeros((20, 23), "u1")
        self.assertTrue(all(v.size == 0 for v in layout(g, []).values()))
        self.assertTrue(all(v[0] == 0 for v in layout(g, [[0, 0, 1, 1]]).values()))
        for q in [[0, 0, 0, 2], [0, -1, 2, 6], [0, 0, 24, 8]]:
            with self.assertRaises(ValueError):
                layout(g, [q])

    def test_common_search_and_trace(self):
        g = np.random.default_rng(1).integers(0, 256, (92, 128), dtype="u1")
        a, basic = bd.regions(g, search="pooled")
        b, full = bd.regions(g, search="layout")
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(basic, full[:, :76], rtol=1e-6, atol=1e-7)
        self.assertEqual(full.shape[1], 156)
        self.assertEqual(
            bd.programs("pooled")["counts"], bd.programs("layout")["counts"]
        )
        for search in ("pooled", "layout"):
            z, result = encode(g, "test", search=search, limit=1, balance=0.25)
            (rule,) = result["offers"]
            path = rule["trees"]
            self.assertEqual(len(path), 24)
            self.assertAlmostEqual(
                rule["mean_vote"], np.mean([t["vote"] for t in path]), places=6
            )
            (part,) = z["structure"]["pieces"]
            self.assertEqual(part["role"], rule["role"])
            self.assertEqual(set(part), {"role", "form", "outline"})


class FitTests(unittest.TestCase):
    def test_nested_automatic_extents(self):
        from .fit_layout import extents, nearest

        z = {
            "structure": {
                "pieces": [
                    {"role": "airplane"},
                    {"role": "jet_engine", "parent": 0},
                    {"role": "engine_intake", "parent": 1},
                ]
            }
        }
        record = {
            "pieces": [
                {"polygon": q}
                for q in ([[1, 1], [8, 9]], [[7, 7], [12, 11]], [[11, 10], [15, 13]])
            ]
        }
        labels = extents(z, record)
        np.testing.assert_array_equal(labels[0][1], [1, 1, 15, 13])
        np.testing.assert_array_equal(labels[1][1], [7, 7, 15, 13])
        boxes = np.array([[1, 1, 15, 13], [1, 1, 15, 13], [1, 1, 15, 13], [1, 1, 4, 4]])
        np.testing.assert_array_equal(nearest(boxes, labels[0][1]), [0, 1])
        z["structure"]["pieces"][2]["parent"] = 2
        with self.assertRaises(ValueError):
            extents(z, record)

    def test_missing_support_abstains(self):
        from .fit_layout import fit

        z = {"structure": {"pieces": [{"role": "bottle"}]}}
        frame = np.zeros((64, 64), "u1")
        record = {"size": [64, 64], "pieces": [{"polygon": [[0, 0], [64, 64]]}]}
        banks = fit([(frame, z, record)], ["bottle"])
        for bank in banks.values():
            self.assertEqual(bank["roles"], {})
        with self.assertRaises(ValueError):
            fit([(frame[:32], z, record)], ["bottle"])
