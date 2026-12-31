"""Small synthetic gallery controls. No archive access."""

import json
import unittest

import numpy as np

from motion import isolate


class IsolateTests(unittest.TestCase):
    def test_cut_before_resize_and_keep_aspect(self):
        mask = np.zeros((96, 124), bool)
        mask[15:45, 20:80] = True
        mask[20:24, 32:40] = False
        image = np.full((*mask.shape, 3), 100, np.uint8)
        a, support = isolate.crop(image, mask)
        image[~mask] = [255, 0, 240]
        b, _ = isolate.crop(image, mask)
        np.testing.assert_array_equal(a, b)
        y, x = np.nonzero(support)
        self.assertEqual(np.ptp(x) + 1, 240)
        self.assertEqual(np.ptp(y) + 1, 120)
        with self.assertRaises(ValueError):
            isolate.crop(image, np.zeros_like(mask))

    def test_outside_pixels_and_mixed_cells(self):
        rng = np.random.default_rng(104)
        im = rng.integers(256, size=(1, 64, 64, 3), dtype=np.uint8)
        book = rng.standard_normal((32, 16)).astype("f")
        visible = np.zeros((1, 64, 64))
        visible[:, 8:56, 8:56] = 1
        visible[:, 24:28, 24:28] = 0.75
        a, cells = isolate.describe(im, visible, book)
        im[visible < 1] = 0
        b, _ = isolate.describe(im, visible, book)
        self.assertGreater(cells[0], 0)
        self.assertLess(cells[0], 12 * 12 - 1)
        for key in ("color", "gray"):
            np.testing.assert_array_equal(a[key], b[key])
        for u, v in zip(a["sift"][0], b["sift"][0], strict=True):
            np.testing.assert_array_equal(u, v)
        empty, counts = isolate.describe(im, visible * 0, book)
        self.assertEqual(counts, [0])
        self.assertFalse(empty["color"].any())

    def test_cyclic_gallery_and_ties(self):
        features = np.eye(24)
        scores = isolate.matrices({"unique": features}, 2)
        for s in scores.values():
            self.assertFalse(s["unique"].any())
        stats, traces = isolate.retrieve(scores, np.array(["aa", "bb"]))
        for desc in stats.values():
            self.assertEqual(desc["unique"]["accuracy"], 0.5)
            self.assertEqual(desc["unique"]["tied_queries"], 24)
        self.assertEqual(len(traces), 5)
        json.dumps(traces, allow_nan=False)

    def test_best_reference(self):
        features = np.repeat(np.eye(2), 12, axis=0)
        features[6] = [0, 1]
        scores = isolate.matrices({"color": features}, 2)
        _, traces = isolate.retrieve(scores, np.array(["aa", "bb"]))
        query = {r["gallery"]: r["queries"][0] for r in traces}
        self.assertEqual(query["six"][-1], 0.5)
        self.assertEqual(query["far3"][-1], 1)
        self.assertEqual(query["far3"][3], 5)

    def test_swapped_histograms_follow_majority(self):
        fg = np.repeat(np.eye(4)[:2], 12, axis=0)
        bg = np.repeat(np.eye(4)[2:], 12, axis=0)
        high = np.full(24, 90)
        low = np.full(24, 10)
        result = isolate.swap((fg, low), (bg, high), 2)
        self.assertEqual(result["original"], 1)
        self.assertEqual(result["follows_background"], 1)
        self.assertEqual(isolate.swap((fg, high), (bg, low), 2)["follows_object"], 1)


if __name__ == "__main__":
    unittest.main()
