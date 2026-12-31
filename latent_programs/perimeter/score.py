"""Offline assessment only. Nothing in inference imports annotation data."""

import json
from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np

from discovery.hidden import interval
from knowledge.grounding import masks

from .data import MODES, ROOT, SUPPORTS, unpack


def assess(x, target, rivals):
    n = x.sum()
    hit = (x & target).sum()
    return [
        float(v)
        for v in [
            hit / max(1, n),
            hit / target.sum(),
            hit / (x | target).sum(),
            x.mean(),
            (x & rivals).sum() / max(1, n),
        ]
    ]


def project(sites, target, other):
    counts, total = sites
    assert np.all(total >= counts) and counts.sum()
    x = (total > 0) & (counts * 2 >= total)
    pred = x[:-1].reshape(32, 32)
    mass = counts[:-1].reshape(32, 32) / counts.sum()
    return assess(pred, target, other) + [
        float(counts[-1] / counts.sum()),
        float(mass[target].sum()),
        float(mass[other].sum()),
        float(counts.sum() / total.sum()),
    ]


def summarize(group, methods, fields):
    by_word = {}
    for w, units in group.items():
        by_word[w] = np.mean([np.mean(a, axis=0) for a in units.values()], axis=0)
    x = np.stack(list(by_word.values()))

    def estimate(values):
        ci = interval(values)
        return dict(zip(fields, ci, strict=True))

    return {
        "words": len(group),
        "units": sum(map(len, group.values())),
        "scores": {name: estimate(x[:, i]) for i, name in enumerate(methods)},
        "contrasts": {
            methods[j] + "-" + methods[i]: estimate(x[:, j] - x[:, i])
            for i, j in combinations(range(len(methods)), 2)
        },
        "by_word": {k: v.tolist() for k, v in by_word.items()},
    }


def run():
    cv2.setNumThreads(1)
    groups = json.loads((ROOT / "base-queries.json").read_text())
    labels = defaultdict(dict)
    ids = {int(i) for rows in groups.values() for g in rows for i in g["sources"]}
    for uid, w, mask in masks(ids):
        labels[str(uid)][w] = mask
    with np.load(ROOT / "base-masks.npz") as z:
        assert list(z["methods"]) == list(SUPPORTS)
        bits = z["values"]
    with np.load(ROOT / "base-sites.npz") as z:
        assert list(z["modes"]) == list(MODES)
        words, sites = z["words"], z["sites"]
    traces = json.loads((ROOT / "base-traces.json").read_text())
    pre = defaultdict(lambda: defaultdict(list))
    post = defaultdict(lambda: defaultdict(list))
    rows = []
    i = 0
    missing = set()
    for w, items in sorted(groups.items()):
        for j, r in enumerate(items):
            assert w == words[i]
            before = []
            key = {}
            for uid, f in zip(r["sources"], r["frames"], strict=True):
                if w not in labels[uid]:
                    before.append(None)
                    missing.add((w, uid))
                    continue
                target = labels[uid][w]
                other = np.logical_or.reduce(list(labels[uid].values())) & ~target
                key[uid] = (target, other)
                estimates = [
                    cv2.resize(
                        unpack(bits, f, k), (32, 32), interpolation=cv2.INTER_AREA
                    )
                    >= 0.5
                    for k in range(4)
                ]
                metrics = [assess(x, target, other) for x in estimates]
                pre[w][uid].append(metrics)
                before.append(metrics)
            after = []
            for a, t in zip(sites[i], traces[i], strict=True):
                uid = t["sources"][0]
                after.append(project(a, *key[uid]) if uid in key else None)
            if len(key) == 3:
                post[w][j].append(after)
            rows.append(
                {
                    "word": w,
                    "pose": j,
                    "sources": r["sources"],
                    "leader": r["leader"],
                    "pre": before,
                    "post": after,
                }
            )
            i += 1
    fields = ["precision", "recall", "iou", "area", "rivals"]
    report = {
        "missing_units": len(missing),
        "missing_requests": sum(v is None for r in rows for v in r["pre"]),
        "pre": summarize(pre, SUPPORTS, fields),
        "post": summarize(
            post,
            MODES,
            fields + ["off_frame", "mass_on_target", "mass_on_rivals", "occupancy"],
        ),
    }
    (ROOT / "source-scores.json").write_text(
        json.dumps(rows, separators=(",", ":")) + "\n"
    )
    (ROOT / "assessment.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report["missing_requests"], report["pre"]["units"], report["post"]["units"])


if __name__ == "__main__":
    run()
