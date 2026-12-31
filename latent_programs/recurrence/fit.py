"""Freeze three-photo membership first, then allow matching by local edge layout."""

import json
from functools import lru_cache, partial

import cv2
import numpy as np

from affinity.fit import fit_groups, pool
from contours.fit import view as observe
from knowledge.fetch import digest
from referents.fit import candidates
from referents.generate import ROOT as ORIGINAL

from .data import CACHE, FIXED, ROOT


def view(record):
    uid, event = record
    return observe(
        record, lambda *_: np.load(CACHE / "support" / f"{uid}-{event[0]}.npy")
    )


def fixed(item, *, name):
    cv2.setNumThreads(1)
    w, records = item

    @lru_cache(maxsize=20)
    def get(uid):
        return view((uid, (w, records[uid][0])))

    original = json.loads((ORIGINAL / (name + "-sources.json")).read_text())[w]
    rows = []
    for m in original:
        batch = pool(
            [(get(k), flip) for k, flip in zip(m["sources"], m["mirror"], strict=True)]
        )
        assert all(batch[-1][k] == m[k] for k in ("sources", "mirror"))
        rows.append(batch)
    return w, rows


def local(v):
    # The same four orientation components under both contrast polarities.
    image = cv2.cvtColor(v.rgb, cv2.COLOR_RGB2GRAY).astype("f")
    u = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    t = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    a = np.stack([abs(u), abs(u + t) * 0.7071, abs(t), abs(u - t) * 0.7071], axis=-1)
    bands = cv2.resize(a, (16, 16), interpolation=cv2.INTER_AREA)
    # Compare departures from the mean energy of that patch and preserve edges.
    code = np.log1p(bands)
    return (code - 0.75 * code.mean(-1, keepdims=True)) * np.clip(
        0.7 + v.desc[..., 2:3], 0, 1
    )


def group(sample):
    x = np.stack([v.desc for v in sample])
    y = np.stack([local(v) for v in sample])

    def dist(a, b):
        return abs(a[:, None] - b[None]).mean((2, 3, 4))

    def cost(a, b):
        return dist(x, a) + 0.36 * dist(y, b)

    same = cost(x, y)
    flip = cost(x[:, :, ::-1], y[:, :, ::-1][:, :, :, [0, 3, 2, 1]])
    distance = np.minimum(same, flip)
    np.fill_diagonal(distance, np.inf)
    scores = np.array([v.score for v in sample])
    rank = scores - 2.6 * np.sort(distance, axis=1)[:, :2].mean(1)
    for _ in range(min(6, len(sample))):
        i = int(rank.argmax())
        nearest = np.argsort(distance[i] - 0.11 * scores)[:2]
        indices = [i, *nearest]
        assert len({sample[j].uid for j in indices}) == 3
        yield [(sample[j], bool(flip[i, j] < same[i, j])) for j in indices]
        rank[i] = -np.inf
        rank[nearest] -= 0.22


def regroup(item):
    cv2.setNumThreads(1)
    w, records = item
    rows = []
    for uid in candidates(records):
        priority, repeat, contrast, gap, struct = records[uid]
        v = view((uid, (w, priority)))
        v.score += float(
            -0.39 * priority
            + 2.25 * repeat
            + 1.32 * contrast
            - 0.58 * gap
            + 1.7 * np.clip(struct, -0.80, 0.80)
        )
        assert np.isfinite(v.score)
        rows.append(v)
    return w, [pool(g) for g in group(rows)]


def snapshot():
    files = [
        ROOT / "fit.json",
        ROOT / "weights.json",
        ROOT / "base.npz",
        FIXED / "base.npz",
    ]
    return {str(p): digest(p) for p in files}


def run():
    cv2.setNumThreads(1)
    FIXED.mkdir(exist_ok=True)
    for phase, name in [("fit", "base"), ("lessons", "lessons")]:
        table = json.loads((ROOT / (phase + "-scores.json")).read_text())
        for folder, func in [(FIXED, partial(fixed, name=name)), (ROOT, regroup)]:
            print(name, folder, flush=True)
            fit_groups(table, name, folder, func)
        if phase == "fit":
            before = snapshot()
    assert snapshot() == before
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")


if __name__ == "__main__":
    run()
