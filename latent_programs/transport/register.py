"""Align three photos and retain confidence in each match for binding and material."""

import cv2
import numpy as np

from affinity.fit import regions
from contours.fit import MASS, XY, average
from contours.fit import register as old
from quality.fit import SIDE, N, blur

from .features import GRID, STEP
from .features import SIDE as SMALL
from .match import encode, field, vote


def warp(a, coords):
    return cv2.remap(a, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def reciprocal(score):
    f = vote(score)
    g = vote(score.T.copy())
    dest = field(GRID) + f
    reverse = warp(g, (dest + 0.5) / STEP - 0.5)
    error = np.linalg.norm(f + reverse, axis=2)
    x, y = (
        np.clip(np.rint((dest + 0.5) / STEP - 0.5).astype(int), 0, len(f) - 1)
        .reshape(-1, 2)
        .T
    )
    evidence = score[np.arange(len(GRID)), y * len(f) + x].reshape(f.shape[:2])
    confidence = np.exp(-0.5 * (error / 9) ** 2) * np.clip(
        (evidence + 0.05) / 0.52, 0, 1
    )
    size = (SIDE,) * 2
    offset = (f + 0.25 * (f - reverse)) / 1.5
    return (
        cv2.resize(offset, size, interpolation=cv2.INTER_LINEAR) * (SIDE / SMALL),
        cv2.resize(confidence, size, interpolation=cv2.INTER_LINEAR),
    )


def match(group):
    # The earlier silhouette-guided estimate is the fallback for weak matches.
    (_, _, context), maps = old(group, return_maps=True)
    images = [sample.rgb[:, :: -1 if flip else 1].copy() for sample, flip in group]
    signed = [sample.sdf[:, :: -1 if flip else 1].copy() for sample, flip in group]
    codes = [
        encode(cv2.resize(a, (SMALL, SMALL), interpolation=cv2.INTER_AREA))
        for a in images
    ]
    displacements = [np.zeros_like(XY)]
    confidence = [np.ones(XY.shape[:2], "f")]
    for i in (1, 2):
        delta, weight = reciprocal(codes[0] @ codes[i].T)
        initial = maps[i] - maps[0]
        # Cautious interpolation preserves a coarse pose under inconsistent motion.
        alpha = 0.18 + 0.64 * weight
        change = delta - initial
        factor = alpha * np.minimum(
            1, 24 / np.maximum(0.001, np.linalg.norm(change, axis=2))
        )
        displacements.append(initial + blur(change * factor[..., None], 1.55))
        confidence.append(weight)
    drift = blur(average(displacements), 3.0)
    moves = np.stack(displacements) - drift
    grids = XY + moves
    aligned = [
        np.stack([warp(a.astype("f"), b) for a, b in zip(array, grids, strict=True)])
        for array in [images, signed]
    ]
    return (*aligned, context), moves, np.stack(confidence)


def registration(group):
    return match(group)[0]


def bind(views, alpha, moves, confidence):
    # Penalize neighboring cells that disagree on where the donors move,
    # or on how reliably each of the three views explains that neighborhood.
    def sample(a):
        return a.reshape(3, N, 4, N, 4, -1).mean((2, 4)).reshape(3, N * N, -1)

    d = sample(moves)
    c = sample(confidence)
    rgb = sample(views)

    def boundary(i, j):
        dc = abs(c[:, i, 0] - c[:, j, 0])
        dif = np.linalg.norm(d[:, i] - d[:, j], axis=2)
        contrast = np.sqrt(np.mean((rgb[:, i] - rgb[:, j]) ** 2, axis=2))
        return average(1.7 * np.log1p(dif) + 1.8 * dc + 0.54 * np.log1p(contrast / 18))

    return regions(views, alpha, boundary=boundary)


def mix(views, signed, ids, confidence):
    # The first view supplies the coordinate system. Estimate colors per binding,
    # combining supported observations more strongly at finer scales.
    grid = ids.repeat(4, 0).repeat(4, 1)
    size = np.maximum(1, np.bincount(grid.ravel()))

    def pool(x):
        return np.stack([np.bincount(grid.ravel(), v.ravel()) / size for v in x])

    valid = (0.09 + 0.91 * np.clip(0.5 + signed / 7, 0, 1)) * (0.26 + 0.74 * confidence)
    low = np.stack([blur(v, 5) for v in views])
    mid = np.stack([blur(v, 1.25) for v in views]) - low
    fine = views - low - mid
    strength = pool(valid)
    agreement = pool((mid * mid).mean(-1))

    # Keep all weights positive and cap any single observation's contribution.
    def weights(a, amount):
        value = a / (a.sum(0) + 1e-8)
        return (1 - amount) * MASS[:, None] + amount * value

    broad = weights(MASS[:, None] * strength, 0.44)
    detail = weights(MASS[:, None] * strength * (agreement + 14) ** 0.34, 0.55)

    def expand(t):
        return np.stack([blur(row[grid].astype("f"), 2.3) for row in t])

    def combine(band):
        w = expand(detail)
        rough = (band * w[..., None]).sum(0)
        power = (band**2).mean(-1)
        # Compare signed multichannel wavelet coefficients with the local consensus.
        dot = (band * rough).mean(-1)
        votes = w * (1 + 0.46 * np.tanh(dot / (12 + 0.21 * power)))
        result = (votes[..., None] * band).sum(0) / votes.sum(0)[..., None]
        incoming = (w * power).sum(0)
        outgoing = (result**2).mean(-1)
        gain = np.sqrt((blur(incoming, 3.0) + 9) / (blur(outgoing, 3.0) + 9)).clip(
            0.88, 1.65
        )
        return result * gain[..., None]

    coarse = (expand(broad)[..., None] * low).sum(0)
    center = coarse.mean((0, 1))
    out = center + 1.14 * (coarse - center) + 1.15 * combine(mid) + 1.22 * combine(fine)
    shares = np.concatenate([broad[:, 1:], detail[:, 1:]], axis=1)
    return out.clip(0, 255).astype("f"), shares
