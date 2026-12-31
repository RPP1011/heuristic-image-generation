"""Competing claims diffuse from separate timed strokes on one shared RGB graph."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu

from contours.support import trace
from contrastive.observe import Q
from recurrence.features import DIM, features
from recurrence.response import upscale, weights
from referents.memory import index, prior
from referents.support import color_map

N = 32
SCALE = 16
FLOOR = 0.18


def operator(rgb):
    # A mass-conserving, discounted random walk. Do not wrap across borders.
    small = cv2.resize(rgb, (N, N), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype("f")
    lab[..., 1:] *= 1.65
    cells = np.arange(N * N).reshape(N, N)
    ids = []
    for axis in range(2):
        d = (np.diff(lab, axis=axis) ** 2).sum(2)
        w = 0.018 + 0.982 / (1 + d / (96 + 0.16 * np.mean(d)))
        a, b = [
            np.take(cells, r, axis=axis).ravel() for r in (range(N - 1), range(1, N))
        ]
        ids.append(
            (
                np.r_[a, b, a, b],
                np.r_[a, b, b, a],
                np.r_[w.ravel(), w.ravel(), -w.ravel(), -w.ravel()],
            )
        )
    i, j, v = [np.concatenate(t) for t in zip(*ids, strict=True)]
    graph = coo_matrix((v.astype(float), (i, j)), shape=(N * N, N * N))
    return splu((eye(N * N) + graph * 28).tocsc())


def seed(event):
    points, mass = trace(event, "fit")
    x, y = np.clip(points * N, 0, N - 0.001).astype(int).T
    data = np.zeros((N, N))
    np.add.at(data, (y, x), mass)
    return cv2.GaussianBlur(data, (5, 5), 0.87, borderType=cv2.BORDER_REPLICATE)


def diffuse(system, seeds):
    scale = seeds.mean((1, 2))[:, None, None]
    x = (seeds / scale).reshape(len(seeds), -1)
    y = system.solve(x.T.copy()).T
    return y.reshape(seeds.shape).clip(0)


def response(bank, uid, words, rgb):
    """Remove the query's own contribution to the prior appearance moments."""
    a = np.stack([bank.totals[w] - bank.events[w].get(uid, 0) for w in words]) / Q
    assert a[:, 0].min() >= 2
    p, common = weights()
    beta = ((a[:, -DIM:] + 12 * common) / (a[:, 1:2] + 12) - common) @ p
    fields = features(rgb) @ beta.T.astype("f")
    raw = upscale(fields, rgb.shape[:2]).reshape(*rgb.shape[:2], len(a))
    bins = index(rgb)
    results = []
    for col, total in zip(raw.transpose(2, 0, 1), a, strict=True):
        _, odds = prior(total[:-DIM])
        visual = 0.75 * color_map(bins, odds) + 0.95 * col.clip(-2, 2)
        results.append(cv2.resize(visual, (N, N), interpolation=cv2.INTER_AREA))
    return np.stack(results)


def competing(target, seen):
    ev, c, r, _ = seen[target]
    others = []
    for w, (e, x, s, quality) in seen.items():
        if w == target or e[3:5] == ev[3:5]:
            continue
        dt = abs(sum(e[3:5]) - sum(ev[3:5])) / 2
        gap = np.linalg.norm(x - c)
        if dt < 350 or gap < 0.045:
            continue
        separation = np.clip((gap - 0.03) / (0.08 + 0.38 * (r + s)), 0, 1)
        certainty = (0.40 + 0.60 * quality) * separation * min(1.0, dt / 780)
        rank = certainty * (0.45 + 0.55 * np.exp(-dt / 5900)) / (1 + gap)
        others.append((float(rank), w, float(certainty)))
    return sorted(others, reverse=True)[:6]


def quantize(log):
    return np.rint(SCALE * log).clip(-127, 127).astype("int8")


def compete(mask, direct, shift, visual, authority):
    """Save log evidence for each term and the alternatives at identical precision."""

    def claim(g, v):
        return quantize(
            np.log(g + FLOOR)
            + np.log(authority)[:, None, None]
            + 0.72 * np.clip(v, -2.1, 2.1)
        )

    def gap(log):
        if len(log) == 1:
            return log[0].astype("i2")
        return log[0].astype("i2") - log[1:].max(0)

    location = claim(direct, 0.0)
    actual = claim(direct, visual)
    wrong = claim(np.concatenate([direct[:1], shift[1:]]), visual)
    exchanged = claim(direct, np.roll(visual, -1, axis=0))
    interior = cv2.distanceTransform(np.pad(mask.astype("u1"), 1), cv2.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    fields = np.stack(
        [
            np.rint(interior * SCALE),
            location[0],
            gap(location),
            gap(wrong),
            gap(exchanged),
            gap(actual),
        ]
    ).astype("i2")
    return fields, actual


def withdraw(inside, scores, count):
    """Keep at least half of the original estimate, with ties retained."""
    if not count or not inside.any():
        return np.zeros(inside.shape, bool)
    median = np.median(scores[inside])
    return inside & (scores < min(-0.50 * SCALE, median))


def shrink(mask, dropped):
    """Lift the removed cells back to the original preview geometry."""
    if not dropped.any():
        return mask
    strength = cv2.resize(
        dropped.astype("f"), mask.shape[::-1], interpolation=cv2.INTER_LINEAR
    )
    trial = mask * (1 - strength)
    if np.sum(trial >= 0.5) < max(10, 0.4 * (mask >= 0.5).sum()):
        return mask
    return trial
