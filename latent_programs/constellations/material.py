"""Estimate one shared, positive mixture of edge patterns per linked region."""

import numpy as np

from contours.fit import MASS
from quality.fit import blur


def mix(views, signed, ids, confidence):
    grid = ids.repeat(4, 0).repeat(4, 1)
    counts = np.maximum(1, np.bincount(grid.ravel()))

    def pool(a):
        return np.stack([np.bincount(grid.ravel(), v.ravel()) / counts for v in a])

    low = np.stack([blur(v, 6.0) for v in views])
    band = np.stack([blur(v, 1.1) for v in views]) - low
    fine = views - low - band
    valid = (0.1 + 0.9 * np.clip(0.5 + signed / 6, 0, 1)) * (0.38 + 0.62 * confidence)
    trust = MASS[:, None] * pool(valid)

    def normalized(w, amount):
        return (1 - amount) * MASS[:, None] + amount * w / np.maximum(w.sum(0), 1e-12)

    color = normalized(trust, 0.48)
    # Inner products of residuals over a region measure agreement on signed
    # edges. Use one leading nonnegative direction for all channels and scales.
    gram = np.zeros((len(counts), 3, 3))
    for field, weight in [(band, 1.0), (fine, 2.25)]:
        lum = field.mean(3)
        for i in range(3):
            gram[:, i, :] += pool(lum * lum[i]).T * weight
    strength = np.sqrt(gram.diagonal(axis1=1, axis2=2) + 36)
    shared = gram / strength[:, :, None] / strength[:, None, :]
    affinity = (np.maximum(0, shared) + 0.055) * np.sqrt(
        strength[:, None, :] * strength[:, :, None]
    )
    affinity *= np.sqrt(trust.T[:, None, :] * trust.T[:, :, None])
    direction = color
    for _ in range(5):
        proposal = np.einsum("nij,jn->in", affinity, direction)
        direction = normalized(proposal + 1e-6, 0.74)
    shares = 0.86 * direction + 0.14 * color

    def weights(a):
        return np.stack([blur(row[grid].astype("f"), 2.2) for row in a])

    def combine(bank, w):
        return (bank * w[..., None]).sum(0)

    base = combine(low, weights(color))
    detail = combine(views - low, weights(shares))
    incoming = (gram.diagonal(axis1=1, axis2=2) * shares.T).sum(1)
    outgoing = np.einsum("nij,in,jn->n", gram, shares, shares)
    gain = np.sqrt((incoming + 35) / (outgoing + 35)).clip(1.0, 1.52)
    center = base.mean((0, 1))
    material = (
        center
        + 1.09 * (base - center)
        + detail * blur(gain[grid].astype("f"), 2.2)[..., None]
    )
    return material.clip(0, 255).astype("f"), np.concatenate(
        [color[:, 1:], shares[:, 1:]], 1
    )
