"""Synthetic stand-ins for the region bank. No images or fitted weights."""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from regions.mix import mix, replay


def fixture(*regions):
    bank = {}
    rows = []
    for key, alpha in enumerate(regions, 1):
        h, w = alpha.shape
        grid = np.zeros((h, w, 5), dtype=np.uint8)
        grid[..., :3] = [key * 4, 10, key]
        grid[..., 3] = np.arange(h * w).reshape(h, w) + 30 * key
        grid[..., 4] = key
        grid[~alpha] = 0
        bank[f"c{key}"] = grid
        bank[f"m{key}"] = np.packbits(alpha.repeat(4, 0).repeat(4, 1))
        rows.append({"annotation": key, "image": 10 * key})
    return SimpleNamespace(classes={"sample": rows}, bank=bank)


class TestMix(unittest.TestCase):
    def setUp(self):
        self.full = np.ones((8, 8), dtype=bool)
        self.model = fixture(self.full, self.full)

    def test_all_orientations_replay_without_rotation(self):
        for side in ("top", "bottom", "left", "right"):
            with self.subTest(side=side):
                model = self.model
                out, packed, trace = mix(model, "sample", side=side, fraction=0.5)
                expect = np.zeros_like(self.full)
                if side == "top":
                    expect[:4] = True
                if side == "bottom":
                    expect[4:] = True
                if side == "left":
                    expect[:, :4] = True
                if side == "right":
                    expect[:, 4:] = True
                self.assertEqual(trace["actual_fraction"], 0.5)
                np.testing.assert_array_equal(out[expect], model.bank["c2"][expect])
                np.testing.assert_array_equal(out[~expect], model.bank["c1"][~expect])
                restored, mask = replay(model, json.loads(json.dumps(trace)))
                np.testing.assert_array_equal(restored, out)
                np.testing.assert_array_equal(mask, packed)
                self.assertFalse(np.shares_memory(out, model.bank["c1"]))
                self.assertFalse(np.shares_memory(packed, model.bank["m1"]))

    def test_alignment_shift_and_hole(self):
        a = np.zeros((8, 9), dtype=bool)
        a[:, 1:6] = True
        b = np.zeros((10, 11), dtype=bool)
        b[1:9, 4:9] = True
        b[3, 6] = False
        model = fixture(a, b)
        out, mask, trace = mix(model, "sample", fraction=0.5)
        self.assertTrue(trace["cells"])
        self.assertTrue((np.diff(np.array(trace["sections"])[:, 1]) >= 0).all())
        self.assertTrue((abs(np.diff(trace["seam"])) <= 1).all())
        self.assertGreater(trace["actual_fraction"], 0)
        self.assertLess(trace["actual_fraction"], 1)
        np.testing.assert_array_equal(out[~a], model.bank["c1"][~a])
        np.testing.assert_array_equal(mask, model.bank["m1"])
        for i, j, u, v in trace["cells"]:
            self.assertTrue(a[i, j] and b[u, v])
            np.testing.assert_array_equal(out[i, j], model.bank["c2"][u, v])
            if u != 3:
                self.assertEqual(v, j + 3)
        self.assertEqual(trace["host_image"], 10)
        self.assertEqual(trace["donor_image"], 20)

    def test_shape_choice_and_override(self):
        narrow = np.zeros_like(self.full)
        narrow[:, 2:5] = True
        model = fixture(self.full, narrow, self.full)
        self.assertEqual(mix(model, "sample")[2]["donor"], 3)
        self.assertEqual(mix(model, "sample", donor=2)[2]["donor"], 2)

    def test_seam_moves_away_from_a_bad_join(self):
        self.model.bank["c2"][3, :, :3] = 31
        _, _, trace = mix(self.model, "sample", fraction=0.5)
        self.assertNotIn(4, trace["seam"])
        self.assertLess(abs(trace["actual_fraction"] - 0.5), 0.2)

    def test_invalid_requests(self):
        for opts in [
            {"host": 1, "donor": 1},
            {"host": 9},
            {"side": "middle"},
            {"fraction": 1},
        ]:
            with self.assertRaises(ValueError):
                mix(self.model, "sample", **opts)
        _, _, trace = mix(self.model, "sample")
        trace["cells"][0][0] = -1
        with self.assertRaises(ValueError):
            replay(self.model, trace)
