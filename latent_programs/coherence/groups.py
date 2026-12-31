"""Fit all three edges of a reflected triangle of observations in one pose."""

import itertools

import cv2
import numpy as np

from recurrence.fit import local


def descriptor(view):
    # Orientation channels share a frame with the signed-distance and color fields.
    def resize(a, n):
        return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2LAB).astype("f")
    inside = np.clip(0.5 + view.sdf / 6, 0, 1)
    mean = (lab * inside[..., None]).sum((0, 1)) / max(inside.sum(), 1)
    centered = (lab - mean) / np.float32([48, 25, 25])
    field = np.clip(centered, -2, 2) * inside[..., None]
    return [
        view.desc,
        local(view),
        resize(field, 8),
        resize(field, 20),
        mean / np.float32([72, 28, 28]),
    ]


def distances(samples):
    rows = [np.stack(v) for v in zip(*(descriptor(t) for t in samples), strict=True)]
    parts = []
    for k, bank in enumerate(rows):
        opposite = bank if k == 4 else bank[:, :, ::-1]
        if k == 1:
            opposite = opposite[:, :, :, [0, 3, 2, 1]]
        a = bank.reshape(len(bank), -1)
        b = opposite.reshape(len(bank), -1)

        def squared(x, y):
            d = (x * x).sum(1)[:, None] + (y * y).sum(1)[None] - 2 * (x @ y.T)
            return np.sqrt(np.maximum(0, d / x.shape[1]))

        d = np.stack([squared(a, a), squared(a, b)])
        d = 0.5 * (d + d.transpose(0, 2, 1))
        other = d[:, ~np.eye(len(samples), dtype=bool)]
        parts.append((d - np.median(other)) / max(0.055, other.std()))
    return np.einsum("i,i...->...", np.float32([0.39, 0.17, 0.13, 0.15, 0.16]), parts)


def triangles(dist):
    # Fix the first member's orientation, then minimize all three edges.
    n = len(dist[0])
    i, j, k = np.array(list(itertools.combinations(range(n), 3))).T
    costs = []
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y, z = dist[a, i, j], dist[b, i, k], dist[a ^ b, j, k]
        costs.append(0.23 * (x + y + z) + 0.31 * np.maximum(np.maximum(x, y), z))
    best = np.argmin(costs, 0)
    flips = np.column_stack([np.zeros(len(best), int), best // 2, best % 2])
    return np.column_stack([i, j, k]), flips, np.min(costs, 0)


def choices(dist, quality, count):
    triples, flips, cost = triangles(dist)
    quality = (quality - np.median(quality)) / max(0.5, quality.std())
    value = 0.77 * quality[triples].mean(1) - cost
    usage = np.zeros(len(quality))
    anchors = set()
    for _ in range(count):
        benefit = quality - 0.88 * usage
        if anchors:
            benefit[list(anchors)] = -np.inf
        lead = np.argmax(benefit[triples], axis=1)
        first = triples[np.arange(len(lead)), lead]
        score = value + 0.33 * benefit[first] - 0.47 * usage[triples].sum(1)
        t = int(score.argmax())
        assert np.isfinite(score[t])
        vec = triples[t]
        a = int(lead[t])
        # The anchor has the strongest evidence. Prefer stronger apparent
        # agreement for the second (more heavily weighted) observation.
        others = [j for j in range(3) if j != a]

        def energy(j, a=a, t=t, vec=vec):
            return (
                dist[flips[t, a] ^ flips[t, j], vec[a], vec[j]] - 0.18 * quality[vec[j]]
            )

        order = [a, *sorted(others, key=energy)]
        ids = vec[order]
        yield (
            list(
                zip(
                    ids.tolist(),
                    (flips[t, order] ^ flips[t, a]).astype(bool).tolist(),
                    strict=True,
                )
            ),
            float(cost[t]),
        )
        anchors.add(int(ids[0]))
        usage[ids] += 1
        # Prefer novel triples, falling back to a new anchor in small pools.
        value[t] -= 12


def group(samples, count):
    for order, cost in choices(
        distances(samples), np.array([v.score for v in samples]), count
    ):
        yield [(samples[i], flip) for i, flip in order], cost
