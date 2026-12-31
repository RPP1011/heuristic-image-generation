"""Evaluation-only analysis of wrong-object coverage and scale."""

import json
from collections import defaultdict

import numpy as np

from discovery.hidden import interval
from knowledge.grounding import masks

from .data import OUT


def compare(mask, target, others):
    def iou(truth):
        return float((mask & truth).sum() / (mask | truth).sum())

    same = iou(target)
    other = max(map(iou, others), default=0.0)
    return [
        same,
        other,
        float(other > same),
        float(same < 0.1),
        float(np.log2(max(1, int(mask.sum())) / target.sum())),
    ]


def main():
    data = np.load(OUT / "proposals.npz")
    labels = defaultdict(dict)
    for uid, name, region in masks(set(map(int, data["ids"]))):
        labels[uid][name] = region
    fields = np.unpackbits(data["fields"][:, [1, -1]], axis=-1).astype(bool)
    expected = {
        (uid, w): np.array(values)[[1, -1], 0]
        for uid, w, values in json.loads((OUT / "matches.json").read_text())
    }
    buckets = {k: defaultdict(list) for k in ["all", "small", "medium", "large"]}
    records = []
    for uid, w, variants in zip(
        map(int, data["ids"]), map(str, data["names"]), fields, strict=True
    ):
        if w not in labels[uid]:
            continue
        truth = labels[uid][w]
        others = [m for name, m in labels[uid].items() if name != w]
        n = int(truth.sum())
        group = "small" if n < 64 else "medium" if n < 256 else "large"
        rows = [compare(m, truth, others) for m in variants]
        assert np.array_equal(expected[uid, w], np.array(rows)[:, 0])
        for key in ["all", group]:
            buckets[key][uid].append(rows)
        records.append([uid, w, n, len(others), rows])
    assert len(expected) == len(records)
    report = {
        "conditions": ["affinity", "registered"],
        "fields": [
            "target",
            "best_other",
            "other_wins",
            "under_tenth",
            "log2_area_ratio",
        ],
    }
    for key, images in buckets.items():
        x = np.stack([np.mean(v, axis=0) for v in images.values()])
        report[key] = {
            "photos": len(x),
            "matches": sum(map(len, images.values())),
            "means": interval(x),
            "delta": interval(x[:, 1] - x[:, 0]),
        }
        print(key, len(x), report[key]["matches"], np.round(x.mean(0), 4))
    (OUT / "alternatives.json").write_text(json.dumps(report, indent=1) + "\n")
    (OUT / "alternatives-rows.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
