"""Rebuild the shared profile checks from a separate set of peak judgments.

Rows contain a frame ID, peak center, width and a training judgment.
Only this offline experiment reads the judgments. No COCO data is used.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from .generalize_study import image, splits
from .outline_shape import features, pose_at
from .profile_shape import HERE, candidates, tables


def examples(extractor=features):
    groups, small = splits()
    allowed = set(groups["development"] + groups["reserved"]) - set(small)
    a, b = tables()
    previous = None
    for i, x, y, d, mark in json.loads((HERE / "outline_samples.json").read_bytes()):
        if i not in allowed or mark not in (-2, -1, 1):
            raise ValueError("Invalid training sample")
        if i != previous:
            previous = i
            g = cv2.cvtColor(image(i, False), cv2.COLOR_RGB2GRAY)
            peaks = candidates(g, b + 0.35 * a, minimum=0.4, limit=5)
        peak = next(
            r for r in peaks if np.allclose(r[1:4], [x, y, d], atol=1e-5, rtol=0)
        )
        # The initial offline survey stored the four peak values as JSON.
        # Preserve its scalar type during subpixel sampling on float32 grids.
        peak = (*map(float, peak[:4]), peak[4])
        pose, _ = pose_at(g, peak, screen=False)
        # Low ranked distractors have a noisy negative label.
        yield extractor(g, pose), np.sign(mark)


def fit_weights(data, labels):
    """Regularized weighted log odds, with equal mass per class."""
    center = data.mean(0)
    scale = data.std(0) + 1e-4
    x = np.clip((data - center) / scale, -4, 4)
    weights = np.where(labels > 0, (labels < 0).sum() / (labels > 0).sum(), 1.0)

    def cost(b):
        pred = (x @ b) * labels
        return (
            np.logaddexp(0, -pred) @ weights + 200 * (b @ b),
            400 * b - (((weights * labels) / (1 + np.exp(pred))) @ x),
        )

    result = minimize(cost, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ArithmeticError(result.message)
    return center, scale, 0.45 * result.x


def checks(data, labels):
    """Fit signed threshold tests and average five prefixes of the sequence."""
    x = np.ascontiguousarray(data.T)
    w = np.where(labels > 0, 0.5 / (labels > 0).sum(), 0.5 / (labels < 0).sum())
    cuts = np.quantile(x, np.linspace(0.05, 0.95, 14), axis=1).T.astype("f")
    bins = np.zeros(x.shape, "i4")
    for cut in cuts.T:
        bins += x > cut[:, None]
    rng = np.random.default_rng(2209)
    count = min(len(x), 120)
    prefixes = [(24, 0.1), (48, 0.15), (96, 0.2), (144, 0.25), (192, 0.3)]
    for epoch in range(192):
        cols = rng.choice(len(x), count, replace=False)
        ids = (bins[cols] + np.arange(count, dtype="i4")[:, None] * 15).ravel()
        total = np.bincount(
            ids, weights=np.tile(w * labels, count), minlength=count * 15
        ).reshape(-1, 15)
        gain = total.sum(1)[:, None] - 2 * np.cumsum(total[:, :-1], axis=1)
        j, l = np.unravel_index(abs(gain).argmax(), gain.shape)
        k = cols[j]
        cut = cuts[k, l]
        delta = np.clip(gain[j, l], -0.999999, 0.999999)
        weight = 0.23 * np.log((1 + delta) / (1 - delta))
        score = np.where(x[k] > cut, weight, -weight)
        w *= np.exp(-score * labels)
        w /= w.sum()
        yield k, cut, weight * sum(c for end, c in prefixes if epoch < end)


def train(samples):
    data, labels = map(np.asarray, zip(*samples, strict=True))
    linear = fit_weights(data, labels)
    tests = np.array(list(checks(data, labels)))
    units = 100000
    return {
        "units": units,
        "linear": np.rint(np.array(linear) * units).astype(int).tolist(),
        "checks": np.rint(tests * [1, units, units]).astype(int).tolist(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    record = train(examples())
    args.output.write_text(json.dumps(record, separators=(",", ":")) + "\n")
