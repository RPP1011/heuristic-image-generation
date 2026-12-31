"""Speech timing from agreement of repeated words across different RGB scenes."""

import json
import re
from collections import defaultdict

import cv2
import numpy as np
import orjson

from quality.data import CACHE as PHOTOS

from .stage import CACHE, OUT

LAGS = np.arange(-1600, 1601, 200)


def narrate(row):
    text, paths = row
    pts = np.array(
        [(t, x, y, i) for i, p in enumerate(paths) for t, x, y in p], float
    ).reshape(-1, 4)
    pts = pts[pts[:, 0].argsort(kind="stable")]
    pts[:, 1:3] /= 4096
    words = []
    for token, a, b in text:
        left, right = pts[:, 0].searchsorted([a, b])
        if right <= left:
            continue
        points = pts[left:right, 1:3]
        mid = np.sort(np.floor(points * 32), axis=0)[len(points) // 2].astype(int)
        for w in re.findall("[a-z]{2,}", token):
            words.append((w, a, b, *mid, len(points)))
    return words, pts


def events(rows, allowed=None):
    seen = defaultdict(list)
    for row in rows:
        words, pts = narrate(row)
        for i, (w, a, b, x, y, count) in enumerate(words):
            if allowed is not None and w not in allowed:
                continue
            # Reuse the same narration priority and median click.
            score = (
                2 * np.exp(-i / 12)
                + 0.45 * np.log1p(count / 10)
                + 0.6 * np.exp(-((x - 15.5) ** 2 + (y - 15.5) ** 2) / 110)
            )
            seen[w].append((score, x, y, a, b, pts))
    for w, entries in seen.items():
        score, x, y, a, b, pts = max(entries, key=lambda v: v[:3])
        yield (
            w,
            float(score + 0.45 * np.log(len(entries))),
            np.array([x, y], int),
            a,
            b,
            pts,
        )


def features(im):
    small = cv2.resize(im, (48, 48), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype("f")
    smooth = cv2.GaussianBlur(lab, (5, 5), 1)
    detail = np.sqrt(
        cv2.GaussianBlur(np.square(lab[:, :, 0] - smooth[:, :, 0]), (7, 7), 1.5)
    )
    light, a, b = smooth.transpose(2, 0, 1)
    vals = np.stack(
        [
            light / 60,
            (a - 128) / 17,
            (b - 128) / 17,
            np.log1p(detail) / 1.1,
            np.hypot(a - 128, b - 128) / 16,
        ],
        axis=-1,
    )
    vals = np.concatenate(
        [vals, np.tanh((vals - np.array([2, 0, 0, 2, 1])) * 1.3)], axis=-1
    )
    return np.clip(vals - vals.mean((0, 1)), -3, 3)


def moments():
    cv2.setNumThreads(1)
    data = orjson.loads((CACHE / "fit.json").read_bytes())
    by = defaultdict(list)
    for uid, rows in data.items():
        im = cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy()
        f = features(im)
        for w, _, _, a, b, pts in events(rows):
            t = pts[:, 0]
            centers = (a + b) / 2 + LAGS
            idx = t.searchsorted(centers)
            idx = np.minimum(idx, len(t) - 1)
            use = np.where(
                abs(t[idx] - centers) <= abs(t[np.maximum(0, idx - 1)] - centers),
                idx,
                np.maximum(0, idx - 1),
            )
            xy = (pts[use, 1:3] * 48).astype(int)
            v = f[xy[:, 1], xy[:, 0]]
            v[abs(t[use] - centers) > 300] = 0
            by[w].append(v.astype("f"))
    signal = np.zeros((len(LAGS), len(LAGS)))
    noise = signal.copy()
    terms = 0
    for word, values in sorted(by.items()):
        n = len(values)
        if n < 12:
            continue
        x = np.array(values, dtype=float)
        total = x.sum(0)
        within = (x @ x.transpose(0, 2, 1)).mean(0)
        signal += (total @ total.T / n - within) / (n - 1)
        noise += within
        terms += 1
    details = {
        "terms": terms,
        "lags": LAGS.tolist(),
        "cross": (signal / terms).round(6).tolist(),
        "within": (noise / terms).round(6).tolist(),
    }
    (OUT / "agreement.json").write_text(
        json.dumps(details, separators=(",", ":")) + "\n"
    )
    print(terms, np.diag(signal / terms).round(3), flush=True)


if __name__ == "__main__":
    moments()
