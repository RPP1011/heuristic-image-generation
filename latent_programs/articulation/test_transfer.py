"""Synthetic COCO poses, with no image dependencies."""

import json
import unittest

import numpy as np

from articulation.transfer import transfer


def _fixture():
    p = np.zeros((17, 3))
    p[0] = [50, 22, 2]
    p[5:, :2] = [
        [70, 40],
        [30, 40],
        [85, 61],
        [14, 31],
        [91, 85],
        [15, 8],
        [61, 90],
        [39, 90],
        [63, 123],
        [35, 120],
        [66, 154],
        [32, 153],
    ]
    p[5:, 2] = 2
    q = p.copy()
    q[[7, 9], :2] = [[90, 52], [106, 64]]
    return p, q


def _transform(p):
    result = p.copy()
    result[:, :2] = p[:, :2] @ np.array([[0, 2], [-2, 0]]) + [340, 70]
    return result


class TestTransfer(unittest.TestCase):
    def test_geometry_and_selection(self):
        p, q = _fixture()
        far = q.copy()
        far[15, :2] = [35, 111]
        result, trace = transfer(p, {"far": far, "b": q, "a": q, "self": p})
        self.assertEqual(trace["target"], "a")
        self.assertFalse(trace["mirrored"])
        self.assertLess(result[9, 1], p[9, 1])
        self.assertLessEqual(trace["motion"], 0.58 * 50)
        self.assertGreaterEqual(trace["motion"], 0.08 * 50)
        fixed = [0, 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16]
        np.testing.assert_array_equal(result[fixed], p[fixed])
        np.testing.assert_array_equal(result[:, 2], p[:, 2])
        for a, b in [
            (5, 7),
            (7, 9),
            (6, 8),
            (8, 10),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
        ]:
            self.assertAlmostEqual(
                np.linalg.norm(p[b] - p[a]), np.linalg.norm(result[b] - result[a])
            )
        np.testing.assert_array_equal((p, q), _fixture())
        json.dumps(trace, allow_nan=False)

    def test_rotation_scale_and_mirror(self):
        p, q = _fixture()
        flip = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
        mirror = q[flip].copy()
        mirror[:, 0] *= -1
        direct, _ = transfer(p, {"q": q})
        reflected, trace = transfer(p, {"mirror": _transform(mirror)})
        self.assertTrue(trace["mirrored"])
        np.testing.assert_allclose(reflected, direct)
        moved, _ = transfer(_transform(p), {"q": q})
        np.testing.assert_allclose(moved, _transform(direct))

    def test_missing_joint(self):
        p, q = _fixture()
        q[9] = [0, 0, 0]
        p[16] = [np.nan, 0, 0]
        result, trace = transfer(p, {"q": q})
        np.testing.assert_array_equal(result[16], p[16])
        by_tip = {s["to"]: s["degrees"] for s in trace["segments"]}
        self.assertAlmostEqual(by_tip[7], by_tip[9])
        json.dumps(trace, allow_nan=False)

    def test_abstention(self):
        p, q = _fixture()
        missing = np.zeros_like(p)
        for src, bank in [
            (p, {}),
            (p, {"same": _transform(p)}),
            (missing, {"a": q}),
            (p, {"x": missing}),
        ]:
            result, trace = transfer(src, bank)
            self.assertIsNone(trace["target"])
            np.testing.assert_array_equal(result, src)
            self.assertIsNot(result, src)
            json.dumps(trace, allow_nan=False)
        with self.assertRaises(ValueError):
            transfer(p[:16], {})

    def test_avoid_crossing_torso(self):
        p, _ = _fixture()
        p[[8, 10], 2] = 0
        p[[7, 9], :2] = [[72, 67], [76, 90]]
        q = p.copy()
        q[[7, 9], :2] = [[50, 65], [34, 90]]
        result, _ = transfer(p, {"cross": q})
        for x, y, _ in result[[7, 9]]:
            self.assertGreater(x, 70 - (y - 40) * 9 / 50)


if __name__ == "__main__":
    unittest.main()
