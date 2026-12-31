"""Evaluation only. No mask, statistic or ranking goes back to generation."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from discovery.freeze import digest
from discovery.hidden import interval
from knowledge.grounding import masks

from .data import ROOT


def score():
    with np.load(ROOT / "predictions.npz") as f:
        ids = f["ids"].astype(int)
        words = f["terms"].tolist()
        methods = f["methods"].tolist()
        pred = f["rgb"] / 256.0
        assert digest(Path("cache/knowledge/coco39.npz")) == str(f["source"])
    with np.load("cache/knowledge/coco39.npz") as f:
        assert np.array_equal(f["ids"].astype(int), ids)
        data = f["grids"][:, 4:-4, 4:-4, :3].astype(float)
    ix = {k: i for i, k in enumerate(ids)}
    records = defaultdict(list)
    for uid, w, mask in masks(set(map(int, ids))):
        center = mask[4:-4, 4:-4]
        if w not in words or center.sum() < 4:
            continue
        i = ix[uid]
        true = data[i][center].mean(0)
        errors = ((pred[words.index(w), :, i] - true) ** 2).mean(1)
        records[w].append([int(uid), int(center.sum()), true.tolist(), errors.tolist()])
    by_word = np.array(
        [np.mean([r[-1] for r in records[w]], 0) for w in sorted(records)]
    )
    stats = {
        "methods": methods,
        "unmatched": sorted(set(words) - set(records)),
        "units": len(records),
        "matched": sum(map(len, records.values())),
        "mse": interval(by_word),
        "mse_reduction": {
            methods[a] + "_vs_" + methods[b]: interval(by_word[:, b] - by_word[:, a])
            for a, b in [(1, 0), (1, 2), (4, 3), (4, 5), (3, 0), (4, 1)]
        },
    }
    print(stats, flush=True)
    for name, record in [("evaluation", records), ("scores", stats)]:
        (ROOT / (name + ".json")).write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    score()
