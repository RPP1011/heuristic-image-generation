"""Test pooled silhouettes on synthetic geometry only."""

import io
import json
import unittest

import numpy as np

from fullscene.shapes import fit, sample


def angle(width=100, height=100, stem=0.3, flip=False):
    points = np.array([[0, 0], [stem, 0], [stem, 0.7], [1, 0.7], [1, 1], [0, 1]], float)
    if flip:
        points[:, 0] = 1 - points[:, 0]
    xy = points * [width, height] + [7, 13]
    return {"bbox": [7, 13, width, height], "segmentation": [xy.ravel().tolist()]}


class ShapeTests(unittest.TestCase):
    def test_alignment_does_not_fill_the_inside_corner(self):
        model = fit([angle(flip=i % 2) for i in range(8)])
        self.assertEqual(model["counts"].tolist(), [8])
        orientations = set()
        for seed in range(10):
            mask, trace = sample(model, seed)
            if trace["flip"]:
                mask = mask[:, ::-1]
            self.assertGreater(mask[:40, :25].mean(), 0.95)
            self.assertLess(mask[:50, 75:].mean(), 0.05)
            self.assertGreater(mask[-25:].mean(), 0.95)
            orientations.add(trace["flip"])
        self.assertEqual(len(orientations), 2)

    def test_families_and_size_budget(self):
        rows = [
            angle(w, 100, stem=0.2 + 0.02 * i)
            for w in (30, 80, 160, 290)
            for i in range(10)
        ]
        model = fit(rows)
        self.assertTrue(all(v.dtype.kind in "ui" for v in model.values()))
        self.assertLess(sum(v.nbytes for v in model.values()), 8192)
        self.assertGreaterEqual(len(model["counts"]), 2)
        self.assertTrue((model["counts"] >= 4).all())
        self.assertEqual(model["counts"].sum(), len(rows))
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **model)
        self.assertLess(buffer.tell(), 8192)
        for seed in range(20):
            mask, trace = sample(model, seed)
            json.dumps(trace, allow_nan=False)
            self.assertEqual(mask.dtype, np.uint8)
            self.assertTrue(np.isin(mask, [0, 1]).all())
            self.assertTrue(
                all(edge.any() for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
            )
            self.assertAlmostEqual(max(mask.shape), 128, delta=2)
            self.assertAlmostEqual(
                mask.shape[1] / mask.shape[0], trace["aspect"], delta=0.1
            )

    def test_registration_matches_family_counts(self):
        rows = [angle(w, flip=bool(i % 2)) for w in (50, 200) for i in range(8)]
        rows.insert(5, {"segmentation": [], "bbox": [0, 0, 5, 5]})
        model, labels, flips = fit(rows, return_labels=True)
        self.assertEqual(labels[5], -1)
        self.assertFalse(flips[5])
        keep = labels >= 0
        np.testing.assert_array_equal(np.bincount(labels[keep]), model["counts"])
        np.testing.assert_array_equal(flips[keep], np.arange(16) % 2 == 1)
        for key, values in fit(rows).items():
            np.testing.assert_array_equal(values, model[key])

    def test_modes_and_determinism(self):
        model = fit([angle(stem=x) for x in (0.25, 0.3, 0.45, 0.55, 0.6, 0.68)])
        a, t = sample(model, 21)
        b, u = sample(model, 21)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(t, u)
        self.assertGreater(
            np.std([sample(model, i)[0].mean() for i in range(15)]), 0.025
        )

    def test_skip_invalid_and_refuse_underfilled_pool(self):
        invalid = [
            {"segmentation": [], "bbox": [0, 0, 10, 10]},
            {"segmentation": {}, "bbox": [0, 0, 1, 1]},
        ]
        with self.assertRaises(ValueError):
            fit([angle()] * 3 + invalid)
        m = fit([angle()] * 4 + invalid)
        self.assertEqual(m["counts"].tolist(), [4])
