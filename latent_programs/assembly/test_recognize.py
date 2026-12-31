"""Synthetic invariance and identity-leakage checks. No dataset access."""

import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .recognize import describe, evaluate


class MatchTest(unittest.TestCase):
    def test_rigid_invariance_and_permutation(self):
        rng = np.random.default_rng(491)
        cloud = rng.uniform(-1, 1, (217, 3))
        other = Rotation.from_rotvec([0.6, -0.1, 1.3]).apply(rng.permutation(cloud)) + [
            0.7,
            -2,
            1,
        ]
        first, second = describe(cloud), describe(other)
        for k in first:
            np.testing.assert_allclose(first[k], second[k], atol=1e-12)

    def test_identical_clouds_are_tied(self):
        clouds = [np.eye(3)] * 13
        report = evaluate(clouds, clouds)
        json.dumps(report, allow_nan=False)
        self.assertNotEqual(report["gallery_order"], list(range(13)))
        for metrics in report["methods"].values():
            self.assertEqual(metrics["top10"], [report["gallery_order"][:10]] * 13)
            for k in ("top1", "top5", "mrr"):
                self.assertAlmostEqual(metrics[k], report["chance"][k])

    def test_target_order_does_not_determine_prediction(self):
        gallery = [np.eye(3) * size for size in range(1, 7)]
        indices = [2, 3, 4, 5, 1, 1]
        result = evaluate(gallery, [gallery[i] for i in indices])
        for method in result["methods"].values():
            self.assertEqual([r[0] for r in method["top10"]], indices)
            self.assertEqual(method["top1"], 0.0)
            self.assertEqual(method["top10"][-1], method["top10"][-2])

    def test_equal_covariance_different_shape(self):
        axis = np.concatenate([np.eye(3), -np.eye(3)])
        cube = np.array(list(np.ndindex(2, 2, 2)), float)
        cube = (2 * cube - 1) / np.sqrt(3)
        a, b = describe(axis), describe(cube)
        np.testing.assert_allclose(a["radius"], b["radius"])
        np.testing.assert_allclose(a["eigenvalues"], b["eigenvalues"])
        self.assertGreater(np.linalg.norm(a["geometry"] - b["geometry"]), 0.01)

    def test_independently_sampled_shells(self):
        rng = np.random.default_rng(812)
        scales = np.array([[1, 0.2, 0.2], [1, 1, 1], [0.4, 0.4, 0.4], [0.8, 0.8, 0.1]])

        def shell(scale, n):
            x = rng.normal(size=(n, 3))
            x = scale * x / np.linalg.norm(x, axis=1, keepdims=True)
            return Rotation.from_rotvec(rng.normal(size=3)).apply(x)

        results = evaluate(
            [shell(s, 301) for s in scales],
            [shell(s, 203) for s in scales],
        )
        self.assertEqual(results["methods"]["geometry"]["ranks"], [1, 1, 1, 1])

    def test_invalid_inputs(self):
        for invalid in ([], [[1, 2, 3]], [[1, np.nan, 3], [2, 4, 6]]):
            with self.assertRaises(ValueError):
                describe(invalid)
        with self.assertRaises(ValueError):
            evaluate([np.eye(3)], [])


if __name__ == "__main__":
    unittest.main()
