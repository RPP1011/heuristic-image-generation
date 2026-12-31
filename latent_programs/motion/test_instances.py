"""Small fixture checks. No dataset files or model weights required."""

import json
import unittest

import numpy as np

from motion import instances as m


def _scene(name, assets, categories, areas):
    return m.Scene(name, None, None, assets, categories, np.array(areas))


class InstanceTests(unittest.TestCase):
    def test_shared_frames(self):
        a = np.zeros(24, int)
        b = a.copy()
        a[[0, 1, 7, 8, 14, 20]] = [500, 105, 110, 100, 95, 96]
        b[[0, 1, 7, 8, 14, 20]] = [50, 120, 100, 130, 95, 96]
        self.assertEqual(m.frames(a, b), [1, 7, 20])
        self.assertEqual(m.frames(a, b * 0), [])

    def test_disjoint_scenes_and_category_negatives(self):
        q = _scene("q", ["a", "a"], [0, 0], [[50, 64], [85, 126]])
        g = _scene(
            "g",
            ["a", "b", "c", "a", "d"],
            [0, 0, 1, 0, 0],
            [[120, 80], [65, 85], [1000, 900], [90, 120], [1, 33]],
        )
        self.assertEqual(list(m.episodes([q, g])), [((0, 1, 1), (1, 0, 1, [1]))])
        self.assertEqual(list(m.episodes([g])), [])
        with self.assertRaises(ValueError):
            m.evaluate([g, g], None)

    def test_background_isolation(self):
        seg = np.zeros((16, 16), np.uint8)
        seg[4:12, 4:12] = 1
        seg[4:7, 4:7] = 0
        image = np.zeros((16, 16, 3), np.uint8)
        image[seg == 1] = [165, 65, 42]
        code = np.ones((4, 4, 5), np.uint8)
        a = m.describe(image, seg, 0, code)
        image[seg == 0] = 255
        b = m.describe(image, seg, 0, code)
        for k in ("mean", "color", "gray", "contrast", "pattern"):
            np.testing.assert_array_equal(a[k], b[k])
        for k in ("local_bg", "frame_bg", "box"):
            self.assertFalse(np.array_equal(a[k], b[k]))

    def test_ties_symmetry_and_unavailable(self):
        scores = np.array([[-np.inf, -np.inf], [1.0, 0.0], [0.0, 1.0], [0.4, 0.4]])
        np.testing.assert_array_equal(m.choices(scores), [0.5, 1.0, 0.0, 0.5])
        np.testing.assert_array_equal(m.choices(scores), 1 - m.choices(scores[:, ::-1]))
        a = {k: np.array([1.0, 0.0]) for k in m.METHODS}
        b = {k: np.array([0.0, 1.0]) for k in m.METHODS}
        b["pattern"] = np.zeros(2)
        correct = m.choices(m.compare(a, a, b))
        self.assertEqual(correct[0], 1.0)
        self.assertEqual(correct[m.METHODS.index("pattern")], 0.5)

    def test_equal_asset_not_equal_triplet(self):
        scores = np.zeros((4, len(m.METHODS)))
        scores[0] = 1.0
        stats = m.summarize(np.array([0, 1, 1, 1]), np.array([5, 5]), scores)
        self.assertEqual(stats["methods"]["color"]["accuracy"], 0.5)
        self.assertEqual(stats["methods"]["color"]["wins"], 1)
        self.assertEqual(stats["color_minus_mean"]["paired"], 0.0)
        json.dumps(stats, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
