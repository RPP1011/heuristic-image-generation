"""Synthetic positive and negative controls. Default tests require no data.

After the primary run, use --pairs to check whether passing variants within
each noun are also different from one another. This exploratory diagnostic
never modifies the recorded results.
"""

import hashlib
import itertools
import json
import sys
import unittest

import numpy as np

from .novelty import (
    EXPANDED,
    RESULT,
    distances,
    observed_poses,
    points,
    pose_change,
    spectrum,
)


class NoveltyChecks(unittest.TestCase):
    def setUp(self):
        t = np.linspace(-1, 1, 64)
        self.lines = np.array(
            [
                t + 0.4j * t**2,
                1.5 + t * 1j,
                -1.2 + np.exp(3j * t) * 0.4,
            ]
        )

    def test_rigid_scaling_and_reflection(self):
        s = self.lines
        for parity in (s, s.conj()):
            other = parity * 3.2 * np.exp(0.937j) + 22 - 15j
            result = pose_change(s, other)
            self.assertFalse(result["pose_pass"])
            self.assertLess(result["pose"], 1e-6)
            self.assertLess(
                distances(spectrum(other[::-1, ::-1]), spectrum(s)[None])[0], 1e-6
            )

    def test_orthogonal_curve_change(self):
        # Preserve local centers and scale/rotation coefficients exactly,
        # but add visible non-similarity distortion to every line.
        s = self.lines
        delta = np.random.default_rng(1).normal(size=s.shape)
        delta -= delta.mean(1, keepdims=True)
        x = s - s.mean(1, keepdims=True)
        proj = np.sum(delta * x.conj(), axis=1) / np.sum(abs(x) ** 2, axis=1)
        changed = s + 0.4 * (delta - proj[:, None] * x)
        score = pose_change(s, changed)
        self.assertFalse(score["pose_pass"])
        self.assertLess(score["pose"], 1e-6)
        self.assertGreater(score["curve_residual"], 0.15)
        self.assertGreater(distances(spectrum(changed), spectrum(s)[None])[0], 0.2)

    def test_relative_configuration_and_training_copy(self):
        s = self.lines
        changed = s.copy()
        changed[1] = 1.5 + 1j * (s[1] - 1.5)
        self.assertTrue(pose_change(s, changed)["pose_pass"])
        self.assertFalse(pose_change(s[:1], changed[1:2])["pose_pass"])
        bank = np.stack([spectrum(s), spectrum(changed)])
        d = distances(spectrum(changed), bank)
        self.assertGreater(d[0], 0.2)
        self.assertEqual(d[1], 0)

    def test_partial_motion(self):
        neutral = self.lines
        candidate = [[0, 0, 0, 0], [1, 0, 90, 0], None]
        rows = [candidate, [None, None, candidate[1]]] + [None] * 46
        [(idx, model, valid, _)] = observed_poses(neutral, rows)
        self.assertEqual(idx, 0)
        self.assertEqual(valid.tolist(), [True, True, False])
        np.testing.assert_allclose(model[1], 2.5 + 1j * (neutral[1] - 1.5))
        self.assertTrue(pose_change(neutral[valid], model)["pose_pass"])
        self.assertFalse(pose_change(model, model)["pose_pass"])


def pairwise():
    study = json.loads(RESULT.read_bytes())
    bank = EXPANDED.read_bytes()
    assert hashlib.sha256(bank).hexdigest() == study["sha256"][str(EXPANDED)]
    bank = json.loads(bank)
    values, failed = [], []
    for word, group in bank.items():
        ids = [i for i, row in enumerate(study["words"][word]) if row["pass"]]
        for i, j in itertools.combinations(ids, 2):
            a, b = points(group[i]), points(group[j])
            trials = pose_change(a, b), pose_change(b, a)
            values.append(min(r["pose"] for r in trials))
            if not all(r["pose_pass"] for r in trials):
                failed.append((word, i, j))
    print(
        json.dumps(
            {
                "pairs": len(values),
                "failed": failed,
                "minimum": min(values, default=None),
                "median": float(np.median(values)) if values else None,
            }
        )
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--pairs"]:
        pairwise()
    else:
        unittest.main()
