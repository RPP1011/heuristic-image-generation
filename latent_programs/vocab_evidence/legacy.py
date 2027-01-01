"""Historical 57-label ridge baseline, for reproduction of the archived experiment only."""

from functools import lru_cache

import numpy as np


def aggregate(raw, w):
    """VLAD with per-center normalization, trained PCA projection and residuals."""
    x = (raw - w["mu"]) @ w["proj"]
    c = w["centers"]
    labels = (2 * x @ c.T - (c * c).sum(1)).argmax(axis=1)
    out = np.zeros_like(c)
    np.add.at(out, labels, x - c[labels])
    out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 0.001)
    return (np.sign(out) * np.sqrt(np.abs(out))).ravel()


def normalize(x, weights):
    return np.clip((x - weights["mean"]) / weights["std"], -4, 4)


@lru_cache(maxsize=1)
def _load():
    from .source import OUT

    with np.load(OUT / "model.npz", allow_pickle=False) as data:
        return dict(data)


def rank(rgb_uint8):
    """Map supported canonical IDs to relative signed scores without making a selection."""
    from .features import describe

    w = _load()
    pooled, raw = describe(rgb_uint8)
    x = np.concatenate([pooled, aggregate(raw, w)])
    score = normalize(x, w) @ w["coef"]
    return {str(w["names"][i]): float(score[i]) for i in np.argsort(-score, kind="stable")}
