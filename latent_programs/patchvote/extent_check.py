"""Separate gesture accuracy from coverage of the rest of the target. Evaluation only."""

from collections import defaultdict

import numpy as np

from claims.data import ROOT as OLD
from discovery.hidden import interval
from integrity.data import ROOT as PRIOR
from integrity.score import read
from knowledge.grounding import masks

from .data import ROOT
from .features import BASE, WORDS
from .fit import STRENGTH
from .score import write

METRICS = ["pointer", "recall", "iou", "far_recall", "far_iou", "empty_far", "missing"]


def priorities():
    candidates = read(PRIOR / "candidates.json")
    with np.load(ROOT / "specificity.npz") as f:
        out = {}
        for u, w, m in zip(f["ids"], f["words"], f["margin"], strict=True):
            if w in WORDS[:BASE]:
                v = candidates[w][u]["previous"]
                out.setdefault(str(w), {})[str(u)] = [v, v + STRENGTH * m, m]
    return out


def best(rows, usable=None):
    out = {}
    for w, choices in sorted(rows.items()):
        ids = [u for u in choices if usable is None or (u, w) in usable]
        if ids:
            out[w] = [
                sorted(ids, key=lambda u, j=j: (-choices[u][j], int(u)))[
                    : (len(ids) + 3) // 4
                ]
                for j in range(3)
            ]
    return out


def leaders():
    banks = [read(root / "base-sources.json") for root in (OLD, ROOT)]
    return {
        w: [[p["sources"][0] for p in bank[w]] for bank in banks]
        for w in sorted(banks[0])
    }


def measure(point, proposal, target):
    if target is None:
        return [0, 0, 0, 0, 0, 0, 1]
    x, y = point
    yy, xx = np.indices((32, 32))
    far = (xx - x) ** 2 + (yy - y) ** 2 > (0.18 * 32) ** 2
    common = proposal & target
    union = proposal | target
    return [
        int(target[y, x]),
        common.sum() / target.sum(),
        common.sum() / union.sum(),
        (common & far).sum() / max(1, (target & far).sum()),
        (common & far).sum() / max(1, (union & far).sum()),
        int(not (target & far).any()),
        0,
    ]


def collect():
    with np.load(ROOT / "sources-features.npz") as f:
        pos = {
            (u, w): p
            for u, w, p in zip(f["ids"], f["words"], f["positions"], strict=True)
            if w in WORDS[:BASE]
        }
    labels = {
        (str(uid), w): m
        for uid, w, m in masks({int(k) for k, _ in pos})
        if (str(uid), w) in pos
    }
    out = defaultdict(dict)
    raw = read(PRIOR / "source-rows.json")
    with np.load(OLD / "sources.npz") as f:
        for u, w, m in zip(
            f["ids"],
            f["words"],
            np.unpackbits(f["masks"][:, 1], axis=-1).astype(bool),
            strict=True,
        ):
            if (u, w) in pos:
                v = measure(pos[u, w], m, labels.get((u, w)))
                np.testing.assert_allclose(
                    [v[2], v[1], v[6]], np.array(raw[w][u][0])[[0, 2, 4]], atol=1e-7
                )
                out[str(w)][str(u)] = v
    return out


def stats(picks, measurements):
    rows = []
    n = 0
    for w, lists in sorted(picks.items()):
        assert len(set(map(len, lists))) == 1
        if lists[0]:
            n += len(lists[0])
            rows.append([[measurements[w][u] for u in ids] for ids in lists])
    values = np.stack([np.mean(a, axis=1) for a in rows])
    return {
        "methods": ["previous", "memory", "advantage"][: values.shape[1]],
        "fields": METRICS,
        "words": len(rows),
        "count": n,
        "means": interval(values),
        "changes": interval(values[:, 1:] - values[:, [0]]),
    }


def analyze(picks, measurements):
    valid = {(u, w) for w, v in measurements.items() for u, m in v.items() if not m[-1]}
    common = {}
    for w, lists in picks["leaders"].items():
        ok = [a for a in zip(*lists, strict=True) if all((u, w) in valid for u in a)]
        if ok:
            common[w] = list(zip(*ok, strict=True))
    return {
        key: stats(v, measurements)
        for key, v in (
            picks
            | {"known_quarter": best(priorities(), valid), "known_leaders": common}
        ).items()
    }


if __name__ == "__main__":
    import sys

    if "--score" in sys.argv:
        rows = collect()
        write("outside-rows", dict(rows))
        results = analyze(read(ROOT / "selected.json"), rows)
        write("outside", results)
        for k, r in results.items():
            print(k, r["words"], r["count"], np.round(np.array(r["means"])[:, :, 0], 4))
    else:
        write("selected", {"quarter": best(priorities()), "leaders": leaders()})
