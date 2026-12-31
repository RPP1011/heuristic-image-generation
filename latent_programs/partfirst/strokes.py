"""Estimate recurring pen trajectories from independent quick sketches."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

cv2.setNumThreads(1)
CACHE = Path("cache/partfirst")
OUT = Path("run/partfirst")
N = 64


def sample(line):
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    grid = np.linspace(0, length[-1], N)
    return np.stack([np.interp(grid, length, col) for col in line.T], axis=1)


def prepare(drawing):
    raw = [np.asarray(s, float).T for s in drawing]
    points = np.concatenate(raw)
    span = np.ptp(points, axis=0)
    center = (points.min(0) + points.max(0)) / 2
    return np.stack(
        [sample((line - center) * 226 / max(1, span.max())) for line in raw]
    )


def poses(examples):
    # Score actual drawing pairs with a soft distance between their curves.
    # No averaging is involved. Flip entire drawings, never isolated parts.
    def grids(lines):
        im = np.ones((72, 72), dtype="u1")
        cv2.polylines(im, list(np.rint(lines * 0.29 + 35.5).astype("i4")), False, 0, 1)
        distance = cv2.distanceTransform(im, cv2.DIST_L2, 5)
        return (1 - im).astype("f"), np.exp(-0.5 * (distance / 4.2) ** 2)

    a, b = map(np.stack, zip(*(grids(x) for x in examples)))
    mass = a.sum((1, 2))
    lines = a.reshape(len(a), -1) / mass[:, None]

    def compare(target):
        q = lines @ target.reshape(len(a), -1).T
        return 0.5 * (q + q.T)

    direct = compare(b)
    reflected = compare(b[:, :, ::-1])
    agreement = np.maximum(direct, reflected)
    neighbors = np.sort(agreement, axis=1)[:, -11:-1].mean(axis=1)
    detail = np.minimum(1, mass / np.percentile(mass, 68))
    score = neighbors * (0.76 + 0.24 * detail)
    return agreement, reflected > direct, score


def features(lines):
    center = lines.mean(1)
    delta = lines - center[:, None]
    radius = np.sqrt(np.mean(np.sum(delta**2, axis=2), axis=1))
    length = np.linalg.norm(np.diff(lines, axis=1), axis=2).sum(axis=1)
    gap = np.linalg.norm(lines[:, 0] - lines[:, -1], axis=1)
    return (
        center,
        delta,
        radius,
        length,
        np.maximum(gap / (1 + length), gap / (4 * radius + 75)),
    )


def match(other, feat):
    # Phase-free matching for closed paths, with either pen direction.
    ca, a, ra, la, ga = feat
    cb, b, rb, lb, gb = features(other)
    pair = (len(a), len(b))
    dot = (a.reshape(len(a), -1) @ b.reshape(len(b), -1).T) / N
    back = (a.reshape(len(a), -1) @ b[:, ::-1].reshape(len(b), -1).T) / N
    reverse = back > dot
    best = np.maximum(dot, back)
    phase = np.zeros(pair, int)
    i, j = np.where((ga[:, None] < 0.15) & (gb[None, :] < 0.15))
    if len(i):
        for rev in (False, True):
            x = b[j, ::-1] if rev else b[j]
            y = np.fft.rfft(a[i], axis=1) * np.conj(np.fft.rfft(x, axis=1))
            scores = np.fft.irfft(y.sum(-1), axis=1) / N
            shifts = scores.argmax(1)
            val = scores[np.arange(len(shifts)), shifts]
            ok = val > best[i, j]
            loc = (i[ok], j[ok])
            best[loc], phase[loc], reverse[loc] = val[ok], shifts[ok], rev
    shape = (2 * (ra[:, None] * rb - best)).clip(min=0) / ((ra[:, None] + 6) * (rb + 6))
    size = np.log((ra[:, None] + 7) / (rb + 7)) ** 2
    extent = np.log((la[:, None] + 12) / (lb + 12)) ** 2
    location = cdist(ca, cb, "sqeuclidean") / ((36 + 0.31 * (ra[:, None] + rb)) ** 2)
    cost = 0.72 * location + 0.66 * shape + 0.33 * size + 0.34 * extent
    score = np.exp(-cost)
    rows, cols = linear_sum_assignment(
        score * (32 + la[:, None].clip(0, 500)) ** 0.35, maximize=True
    )
    return [
        (i, j, float(score[i, j]), bool(reverse[i, j]), int(phase[i, j]))
        for i, j in zip(rows, cols)
    ]


def candidates(idx, examples, agreement, reflected):
    ref = examples[idx]
    feat = features(ref)
    matches = [[] for _ in ref]
    for j in agreement[idx].argsort()[::-1]:
        if j == idx:
            continue
        other = examples[j] * ([-1, 1] if reflected[idx, j] else [1, 1])
        for i, k, q, rev, phase in match(other, feat):
            if q < 0.28:
                continue
            curve = other[k, ::-1] if rev else other[k]
            matches[i].append(
                (
                    q * agreement[idx, j] ** 1.6,
                    int(j),
                    int(k),
                    rev,
                    phase,
                    np.roll(curve, phase, axis=0),
                )
            )
    for m in matches:
        m.sort(reverse=True, key=lambda r: r[0])
    lengths = feat[3].clip(38, 470) ** 0.6
    support = np.array(
        [sum(r[0] for r in m[:5]) / 5 if len(m) >= 2 else 0 for m in matches]
    )
    score = np.average(support, weights=lengths)
    return matches, score


def register(base, curve):
    # Align bends by selecting nearby positions along each matched stroke.
    # Restrict index drift and keep the pen trajectory monotone.
    def norm(a):
        v = a - a.mean(0)
        return v / np.sqrt(100 + np.mean(np.sum(v * v, axis=1)))

    cost = cdist(norm(base), norm(curve), "sqeuclidean")
    x = np.arange(N)
    cost += 0.0025 * (x[:, None] - x) ** 2
    cost[0, 1:] = 1e6
    parent = []
    for i in range(1, N):
        previous = np.r_[1e6, 1e6, cost[i - 1]]
        choices = np.array([previous[2:] + 0.02, previous[1:-1], previous[:-2] + 0.02])
        parent.append(choices.argmin(0))
        cost[i] += choices.min(0)
    idx = [N - 1]
    for row in reversed(parent):
        idx.append(idx[-1] - row[idx[-1]])
    return curve[idx[::-1]]


def attach(parts, ref):
    # Identify contact by matching endpoint neighborhoods to other
    # trajectories. Drop displacements smoothly towards the interior.
    lines = [np.asarray(p["points"]) for p in parts]
    old = [ref[p["strokes"][0]] for p in parts]
    links = []
    for i, (a, line) in enumerate(zip(old, lines)):
        other = [j for j in range(len(lines)) if j != i]
        span = np.linalg.norm(np.ptp(a, axis=0))
        updated = line.copy()
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        for side in (0, -1):
            if len(other) == 0:
                continue
            d, j, k = min(
                (float(np.linalg.norm(a[side] - old[j][k])), j, int(k))
                for j in other
                for k in [np.linalg.norm(a[side] - old[j], axis=1).argmin()]
            )
            if d > min(17, 6 + span * 0.1):
                continue
            diff = np.linalg.norm(line[side] - lines[j], axis=1)
            l = int(
                (diff + 0.35 * np.linalg.norm(lines[j] - lines[j][k], axis=1)).argmin()
            )
            if diff[l] > 42:
                continue
            offset = lines[j][l] - line[side]
            if l in (0, N - 1):
                offset *= 0.5
            weight = np.exp(
                -abs(length - length[side]) / max(4, min(22, length[-1] * 0.27))
            )
            updated += weight[:, None] * offset
            links.append([i, side, j, l])
        if np.linalg.norm(a[0] - a[-1]) < min(14, 0.17 * span):
            updated[[0, -1]] = updated[[0, -1]].mean(0)
        parts[i]["points"] = updated.clip(0, 255).round(2).tolist()
    return links


def acquire(drawings):
    examples = [prepare(s) for s in drawings]
    agreement, reflected, score = poses(examples)
    best = -np.inf
    for idx in score.argsort()[-12:]:
        matches, support = candidates(idx, examples, agreement, reflected)
        value = 0.35 * score[idx] + 0.65 * support
        if value > best:
            anchor, groups, best = int(idx), matches, value
    ref = examples[anchor]
    parts = []
    for i, m in enumerate(groups):
        if len(m) < 2:
            continue
        keep = m[:5]
        weights = np.asarray([q[0] for q in keep])
        aligned = [register(ref[i], q[-1]) for q in keep]
        points = 0.34 * ref[i] + 0.66 * np.average(aligned, axis=0, weights=weights)
        sources = [anchor] + [q[1] for q in keep]
        assert len(set(sources)) == len(sources) >= 3
        parts.append(
            {
                "points": (points + 127.5).clip(0, 255).round(2).tolist(),
                "sources": sources,
                "strokes": [i] + [q[2] for q in keep],
                "reflected": [False]
                + [bool(reflected[anchor, j]) for j in sources[1:]],
                "reversed": [False] + [q[3] for q in keep],
                "phase": [0] + [q[4] for q in keep],
                "weights": [0.34]
                + (0.66 * weights.astype(float) / weights.sum()).round(6).tolist(),
            }
        )
    links = attach(parts, ref)
    return {"parts": parts, "anchor": anchor, "contacts": links}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    dev = parser.parse_args().dev
    data = json.loads((CACHE / ("dev.json" if dev else "train.json")).read_text())
    dest = CACHE / "strokes_dev.json" if dev else OUT / "strokes.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    programs = {}
    for word, examples in data.items():
        program = acquire(examples)
        assert program["parts"], word
        programs[word] = program
    dest.write_text(json.dumps(programs, separators=(",", ":")) + "\n")
    print(
        len(programs),
        "programs",
        sum(len(p["parts"]) for p in programs.values()),
        "parts",
    )


if __name__ == "__main__":
    main()
