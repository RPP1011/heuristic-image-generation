"""Fit two cabin profiles and verify local structural measurements from visual marks."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from . import motorcar_shape as mc
from .measure_anchors import fit
from .profile_shape import HERE


def collect(task):
    g, items, seed = task
    rng = np.random.default_rng(seed)
    positives = [[], []]
    neg = []
    for d, f in mc.levels(g):
        step = d / mc.CELLS
        h, w = f.shape[:2]
        if not items:
            for _ in range(2):
                j = rng.integers(0, h - mc.H + 1)
                l = rng.integers(0, w - mc.W + 1)
                neg.append(f[j : j + mc.H, l : l + mc.W].copy())
            continue
        for left, top, right, bottom, *_ in items:
            width = right - left
            height = bottom - top
            if (
                height < 5
                or width < 10
                or not 0.28 < height / width < 1.12
                or abs(np.log(width / d)) > 0.165
            ):
                continue
            x = (left + right) * 0.5 / step - mc.CX
            y = (top + bottom) * 0.5 / step - mc.CY
            side = int(height < 0.595 * width)
            for j in range(round(y) - 1, round(y) + 2):
                if not (0 <= j <= h - mc.H and abs(y - j) < 0.67):
                    continue
                for l in range(round(x) - 1, round(x) + 2):
                    if not (0 <= l <= w - mc.W and abs(x - l) < 0.91):
                        continue
                    positives[side].append(f[j : j + mc.H, l : l + mc.W].copy())
    return positives, neg


def hard(task):
    g, items, weights = task
    groups = [[], []]
    for score, x, y, d, k, patch in mc.scan(
        mc.levels(g), weights, limit=5, training=True
    ):
        if any(
            abs(x - (l + r) * 0.5) < 0.55 * max(d, r - l)
            and abs(y - (t + b) * 0.5) < 0.47 * max(d * 0.72, b - t)
            for l, t, r, b, *_ in items
        ):
            continue
        if len(groups[k]) < 3:
            groups[k].append(patch)
    return groups


def templates(pool, frames, marks):
    ids = sorted(frames)
    np.random.default_rng(235).shuffle(ids)
    positive = [[], []]
    base = []
    jobs = [
        (frames[i], marks.get(i, []), j)
        for j, i in enumerate(ids)
        if marks.get(i) or j < 164
    ]
    for pos, neg in pool.imap(collect, jobs, chunksize=5):
        for k in range(2):
            positive[k].extend(pos[k])
        base.extend(neg)
    print("training", list(map(len, positive)), len(base), flush=True)
    negatives = [base.copy(), base.copy()]
    coef = [None, None]
    for start, end in [(0, 280), (280, 950), (950, 1770), (0, 0)]:
        coef = pool.starmap(
            fit, [(positive[k], negatives[k], coef[k]) for k in range(2)]
        )
        weights = np.array(
            [np.round(a[:-1].reshape(mc.H, mc.W, 8), 5) for a in coef], dtype="f"
        )
        print("cycle", start, end, [round(float(a[-1]), 4) for a in coef], flush=True)
        if not end:
            break
        jobs = ((frames[i], marks.get(i, []), weights) for i in ids[start:end])
        for hard_neg in pool.imap(hard, jobs, chunksize=5):
            for k in range(2):
                negatives[k].extend(hard_neg[k])
    return weights


def quality(rows, truth):
    boxes = mc.boxes(rows)
    if not truth:
        return np.zeros(len(rows))
    target = np.array([q[:4] for q in truth])
    a, b = np.split(target, 2, axis=1)
    center, span = np.split(boxes, 2, axis=1)
    left = (center - 0.5 * span)[:, None, :]
    right = (center + 0.5 * span)[:, None, :]
    area = (np.minimum(right, b) - np.maximum(left, a)).clip(0).prod(-1)
    return (area / (span.prod(1)[:, None] + (b - a).prod(1) - area)).max(1)


def variations(truth):
    for l, t, r, b, *_ in truth:
        width = r - l
        height = b - t
        if width < 10 or height < 5 or not 0.27 < height / width < 1.15:
            continue
        x, y = (l + r) * 0.5, (t + b) * 0.5
        h = width * mc.ASPECTS[int(height < width * 0.595)]
        for dx, dy, s in [
            (0, 0, 1),
            (-0.06, 0, 0.95),
            (0.06, 0, 1.05),
            (0, -0.07, 0.96),
            (0, 0.07, 1.04),
        ]:
            yield x + dx * width, y + dy * height, width * s, h * s


def samples(task):
    g, rows, truth = task
    overlap = quality(rows, truth)
    extra = list(variations(truth))
    b = mc.boxes(rows).tolist() + extra
    features = mc.describe(g, b)
    return features, np.r_[overlap, np.ones(len(extra))]


def checks(pool, frames, proposals, marks):
    from .measure_near import rules

    ids = sorted(frames)
    jobs = (
        (frames[i], proposals[i], marks.get(i, [])) for i in ids if len(proposals[i])
    )
    data = []
    for f, s in pool.imap(samples, jobs, chunksize=6):
        for v, iou in zip(f, s, strict=True):
            if iou > 0.45:
                data.append((v, 1, 4.0))
            elif iou < 0.14:
                data.append((v, -1, 1.0))
    return rules(data)


def measure(task):
    g, weights = task
    return np.array(mc.scan(mc.levels(g), weights), dtype="f").reshape(-1, 12)


def scaled(marks, frames):
    return {
        int(i): [
            [*(np.array(r[:4]) * np.tile(frames[int(i)].shape[::-1], 2)), r[4]]
            for r in rr
        ]
        for i, rr in marks.items()
    }


def read(i):
    from .catalog import ROOT
    from .generalize_study import image
    from .observe import read_image

    path = ROOT / f"cache/contours/{i}.jpg"
    return mc.frame(read_image(path) if path.exists() else image(i, False))


def shelf(g):
    h, w = g.shape
    rows = []
    for d in (13, 17, 22, 29, 38, 50, 66, 87, 114, 149, 196):
        if d > w:
            break
        step = d / 10
        im = cv.resize(
            g, None, fx=1 / step, fy=1 / step, interpolation=cv.INTER_AREA
        ).astype("f")
        if min(im.shape) < 8:
            break
        z = cv.copyMakeBorder(im, 10, 5, 5, 5, cv.BORDER_REPLICATE)
        m = cv.blur(z, (7, 1))
        f = cv.blur(z, (3, 1))
        dev = np.sqrt((cv.blur(z * z, (7, 1)) - m * m).clip(0))

        def r(a, u=0, v=0, im=im):
            return a[10 + v : 10 + v + len(im), 5 + u : 5 + u + im.shape[1]]

        road = 0.5 * (r(m, 0, 2) + r(m, 0, 3))
        base = r(m)
        rise = road - base
        body = np.maximum(r(m, 0, -2), r(m, 0, -3)) - base
        strength = np.minimum(body, rise)
        noise = r(dev, 0, 2) + abs(r(m, 0, 2) - r(m, 0, 3))
        consistency = np.minimum(r(f, -3, 2) - r(f, -3), r(f, 3, 2) - r(f, 3))
        outer = np.maximum(r(f, -5) - r(f, -3), r(f, 5) - r(f, 3))
        peak = (strength + 0.4 * consistency + 0.25 * outer) / (
            28 + 0.22 * noise + 0.12 * r(dev)
        )
        local = (
            (peak == cv.dilate(peak, np.ones((3, 5), "u1")))
            & (strength > 8)
            & (peak > 0.5)
        )
        y, x = np.where(local)
        if not len(y):
            continue
        best = np.argsort(-peak[y, x])[:16]
        for k in best:
            u = float((x[k] + 0.5) * step)
            v = float((y[k] + 0.95) * step)
            if not (0.15 * h < v < h and min(u, w - u) > 0.27 * d):
                continue
            for ratio in (0.72, 0.465):
                rows.append([u, v - 0.48 * d * ratio, d, d * ratio])
    return np.array(rows).reshape(-1, 4)


def contact_samples(task):
    i, g, t = task
    b = shelf(g)
    extra = list(variations(t))
    if extra:
        b = np.vstack([b, extra])
    if not len(b):
        return []
    q = np.zeros(len(b))
    for v in t:
        c, d = np.split(np.array(v[:4]), 2)
        l = b[:, :2] - 0.5 * b[:, 2:]
        r = l + b[:, 2:]
        overlap = (np.minimum(r, d) - np.maximum(l, c)).clip(0).prod(1)
        q = np.maximum(q, overlap / ((d - c).prod() + b[:, 2:].prod(1) - overlap))
    rng = np.random.default_rng(i + 351)
    take = np.r_[np.where(q >= 0.45)[0], rng.permutation(np.where(q < 0.18)[0])[:24]]
    if not len(take):
        return []
    return [
        (v, 1 if s > 0.4 else -1, 4 if s > 0.4 else 1)
        for v, s in zip(mc.compact(g, b[take]), q[take])
    ]


def export(weights, model, contact):
    return {
        "templates": np.rint(weights * 1e5).astype("i").tolist(),
        "checks": model,
        "contact": contact,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    cv.setNumThreads(1)
    marks = json.loads((HERE / "motorcar_marks.json").read_bytes())
    ids = sorted(marks["pool"])
    with Pool(args.jobs) as pool:
        frames = dict(zip(ids, pool.imap(read, ids, chunksize=8), strict=True))
        annotations = scaled(marks["boxes"], frames)
        weights = templates(pool, frames, annotations)
        rows = dict(
            zip(
                ids,
                pool.imap(measure, ((frames[i], weights) for i in ids), chunksize=8),
                strict=True,
            )
        )
        model = checks(pool, frames, rows, annotations)
        from .measure_near import rules

        jobs = ((i, frames[i], annotations.get(i, [])) for i in ids)
        extra = rules(
            [
                r
                for batch in pool.imap(contact_samples, jobs, chunksize=10)
                for r in batch
            ]
        )
    args.output.write_text(
        json.dumps(export(weights, model, extra), separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
