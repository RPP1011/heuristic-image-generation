"""Candidates for a repeating primitive within the unclaimed part of a photograph."""

import cv2
import numpy as np

from .residual import reverse_map, verify_photo


def runs(rgb, source, *, forecast=False):
    """Scan for four aligned cells. Forecast mode commits to an endpoint before looking beyond it."""
    verify_photo(rgb, source)
    mask = source["valid"] if "valid" in source else reverse_map(source)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    gray[~mask] = 0
    for axis in [0, 1]:
        g = gray.T.copy() if axis else gray
        free = mask.T.copy() if axis else mask
        h, w = g.shape
        candidates = []
        future = {}
        for p in range(5, min(30, w // 4, h + 1)):
            # For a stack of four adjacent square cells, predictability is
            # variation shared across repeats divided by total variation.
            def mean(a, p=p):
                z = cv2.integral(a, sdepth=cv2.CV_64F)
                diff = z[p:] - z[:-p]
                return (diff[:, p:] - diff[:, :-p]) / (p * p)

            def cells(a, p=p):
                return [a[:, k * p : a.shape[1] - (3 - k) * p] for k in range(4)]

            valid = np.logical_and.reduce(cells(mean(free.astype("u1")) > 0.99999))
            if not valid.any():
                continue
            avg = sum(cells(g)) * 0.25
            centered = mean(avg * avg)
            energy = sum(cells(mean(g * g))) * 0.25
            # Variation parallel to repetition only. A single plain horizontal
            # edge has no predictive value in the horizontal scan.
            a = cv2.blur(avg, (p, 1), anchor=(0, 0))
            horizontal = np.maximum(
                0,
                centered
                - cv2.blur(a * a, (1, p), anchor=(0, 0))[
                    : centered.shape[0], : centered.shape[1]
                ],
            )
            total = np.maximum(0, centered - mean(avg) ** 2)
            score = (
                horizontal
                / (horizontal + np.maximum(0, energy - centered) + 100)
                * (horizontal / (total + 20)) ** 0.3
            )
            score[~valid] = 0
            if score.max() < 0.56:
                continue
            if forecast:
                # Fixed cuts spaced four pixels apart. Only scores from the
                # visible prefix compete at each cut, never scores to its right.
                for stop in range(4 * p, w - p + 1, 4):
                    x = stop - 4 * p
                    y = int(np.argmax(score[:, x]))
                    val = float(score[y, x])
                    if val >= 0.56 and val > future.get(stop, (-1,))[0]:
                        future[stop] = (val, axis, x, y, p)
                continue
            for _ in range(2):
                y, x = np.unravel_index(np.argmax(score), score.shape)
                if score[y, x] < 0.56:
                    break
                candidates.append((float(score[y, x]), axis, int(x), int(y), p))
                score[max(0, y - p) : y + p, max(0, x - 4 * p) : x + 4 * p] = 0
        if forecast:
            yield from future.values()
            continue
        keep = []
        for record in sorted(candidates, reverse=True):
            _, _, x, y, p = record
            if any(
                max(0, min(x + 4 * p, a + 4 * b) - max(a, x))
                * max(0, min(y + p, t + b) - max(y, t))
                > 0.35 * min(p * p * 4, b * b * 4)
                for _, _, a, t, b in keep
            ):
                continue
            keep.append(record)
            if len(keep) == 4:
                break
        yield from keep


SIDE = 16


def tiles(rgb, run):
    _, axis, x, y, p = run
    im = rgb.transpose(1, 0, 2) if axis else rgb
    part = im[y : y + p, x : x + 4 * p]
    g = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY).astype("f")
    return g.reshape(p, 4, p).transpose(1, 0, 2)


def unit(a):
    a = a - a.mean(axis=(-2, -1), keepdims=True)
    return a / np.maximum(1e-6, np.linalg.norm(a, axis=(-2, -1), keepdims=True))


def feature(rgb, run):
    return unit(
        cv2.resize(
            tiles(rgb, run).mean(0), (SIDE, SIDE), interpolation=cv2.INTER_LINEAR
        )
    )


def variants(x, grid=False):
    if grid:
        return np.stack(
            [
                np.roll(x, (k, j), axis=(-2, -1))
                for k in range(SIDE)
                for j in range(SIDE)
            ],
            axis=-3,
        )
    return np.stack(
        [np.roll(q, i, axis=-1) for q in (x, x[..., ::-1]) for i in range(SIDE)],
        axis=-3,
    )


def aligned(x, i, grid=False):
    if grid:
        return np.roll(x, (-(i // SIDE), -(i % SIDE)), axis=(0, 1))
    # Inverse of the variant transform, used before pooling.
    a = np.roll(x, -(i % SIDE), axis=-1)
    return a if i < SIDE else a[:, ::-1]


def outline(x):
    """Trace a bounded number of polygons from an aligned cross-photo vote."""
    mask = (x < 0).astype("u1")
    shapes = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        if cv2.contourArea(contour) < 5:
            continue
        points = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
        if len(points) < 3:
            continue
        if len(points) > 10:
            return []
        shapes.append(points.ravel().tolist())
    return shapes if len(shapes) <= 3 else []


def template(polygons):
    a = np.ones((SIDE, SIDE), "f")
    for poly in polygons:
        cv2.fillPoly(a, [np.asarray(poly, "i").reshape(-1, 2)], 0)
    return unit(a)


def responses(x, protos, grid=False):
    bank = variants(np.stack(protos), grid).reshape(len(protos), -1, SIDE * SIDE)
    v = (x.reshape(len(x), -1) @ bank.reshape(-1, SIDE * SIDE).T).reshape(
        len(x), len(protos), -1
    )
    return v.max(-1), v.argmax(-1)


def discover(items, limit=10, minimum=5, grid=False):
    """Greedy coverage of independent photo IDs. Only quantized polygons survive."""
    if len(items) < minimum:
        return []
    ids = np.array([r[0] for r in items])
    features = np.stack([r[-1] for r in items])
    scores, phase = responses(features, features, grid)
    remaining = np.ones(len(items), bool)
    patterns = []
    for _ in range(limit):
        best = None
        for i in np.flatnonzero(remaining):
            # Each image gets a single vote, even if it has many overlapping proposals.
            idx = {}
            for j in np.argsort(-scores[:, i]):
                if scores[j, i] < 0.68:
                    break
                if remaining[j]:
                    idx.setdefault(ids[j], j)
            if len(idx) < minimum:
                continue
            quality = sum(float(scores[j, i] - 0.6) for j in idx.values())
            if best is None or quality > best[0]:
                best = (quality, i, list(idx.values()))
        if best is None:
            break
        _, i, neighbors = best
        pooled = np.mean(
            [aligned(features[j], phase[j, i], grid) for j in neighbors], axis=0
        )
        # Choose the seam that cuts the fewest dark components.
        if grid:
            pooled = np.roll(
                pooled,
                -int(np.argmax(pooled.mean(1) + np.roll(pooled.mean(1), 1))),
                axis=0,
            )
        seam = int(np.argmax(pooled.mean(0) + np.roll(pooled.mean(0), 1)))
        poly = outline(np.roll(pooled, -seam, axis=1))
        if not poly:
            remaining[i] = False
            continue
        strength, _ = responses(features, [template(poly)], grid)
        fits = remaining & (strength[:, 0] >= 0.59)
        if len(set(ids[fits])) < minimum:
            remaining[i] = False
            continue
        patterns.append(
            {
                "polygons": poly,
                "support": len(set(ids[fits])),
                "contributors": [int(ids[j]) for j in neighbors],
            }
        )
        remaining[fits] = False
        remaining[i] = False
    return patterns


def lattices(rgb, source, *, hidden=None):
    """Seek energy shared in both directions in a three-by-three region."""
    verify_photo(rgb, source)
    free = source["valid"] if "valid" in source else reverse_map(source)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    g[~free] = 0
    if hidden is not None:
        g[hidden] = 0
    h, w = g.shape
    best = []
    for p in range(4, min(22, h // 3, w // 3)):

        def stack(a, p=p):
            return sum(
                a[i * p : i * p + h - 2 * p, j * p : j * p + w - 2 * p]
                for i in range(3)
                for j in range(3)
            )

        def box(a, n=1, p=p):
            s = cv2.integral(a, sdepth=cv2.CV_64F)
            d = s[p * n :] - s[: -p * n]
            return (d[:, p * n :] - d[:, : -p * n]) / (p * p * n * n)

        valid = box(free.astype("u1"), 3) > 0.99999
        if not valid.any():
            continue
        if hidden is None:
            avg = stack(g) / 9
            energy = box(g * g, 3)
        else:
            counts = stack((~hidden).astype("f"))
            valid &= box((counts < 4).astype("u1")) == 0
            avg = stack(g) / np.maximum(1, counts)
            energy = box(stack(g * g) / np.maximum(1, counts))
        sq = box(avg * avg)
        var = sq - box(avg) ** 2
        hor = (
            sq
            - cv2.blur(
                cv2.blur(avg, (p, 1), anchor=(0, 0)) ** 2, (1, p), anchor=(0, 0)
            )[: var.shape[0], : var.shape[1]]
        )
        ver = (
            sq
            - cv2.blur(
                cv2.blur(avg, (1, p), anchor=(0, 0)) ** 2, (p, 1), anchor=(0, 0)
            )[: var.shape[0], : var.shape[1]]
        )
        score = var / (var + np.maximum(0, energy - sq) + 80)
        score[(~valid) | (np.minimum(hor, ver) < 0.30 * var)] = 0
        y, x = np.unravel_index(np.argmax(score), score.shape)
        if score[y, x] > 0.32:
            best.append((float(score[y, x]), 0, int(x), int(y), p))
    return sorted(best, reverse=True)[:1]


def grid_tile(rgb, run, hidden=None):
    _, _, x, y, p = run
    gray = cv2.cvtColor(rgb[y : y + 3 * p, x : x + 3 * p], cv2.COLOR_RGB2GRAY).astype(
        "f"
    )
    cells = gray.reshape(3, p, 3, p)
    if hidden is None:
        return cells.mean((0, 2))
    mask = ~hidden[y : y + 3 * p, x : x + 3 * p].reshape(3, p, 3, p)
    return (cells * mask).sum((0, 2)) / np.maximum(1, mask.sum((0, 2)))


def grid_feature(rgb, run, hidden=None):
    return unit(
        cv2.resize(
            grid_tile(rgb, run, hidden), (SIDE, SIDE), interpolation=cv2.INTER_LINEAR
        )
    )
