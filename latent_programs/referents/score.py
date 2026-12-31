"""Open polygons only after saving every speech score and proposed outline."""

import json
from collections import defaultdict

import numpy as np

from contours.score import measure
from discovery.hidden import interval
from knowledge.grounding import masks
from seams.distractors import compare
from seams.score import COLUMNS, boundary_f1, summarize

from .data import OUT


def auc(values, present):
    a = values[present]
    b = np.sort(values[~present])
    low = b.searchsorted(a, side="left")
    high = b.searchsorted(a, side="right")
    return float((low + high).mean() / (2 * len(b)))


def presence(names, scores, valid, matched):
    counts = {}
    eligible = {}
    for w in sorted(set(names.tolist())):
        idx = names == w
        counts[w] = [int(idx.sum()), int(matched[idx].sum()), w in valid]
        if w not in valid or np.unique(matched[idx]).size < 2:
            continue
        earlier, current = [auc(column, matched[idx]) for column in scores[idx].T]
        eligible[w] = [earlier, current, current - earlier]
    assert eligible
    return {
        "counts_columns": ["spoken", "matched", "eligible_category"],
        "counts": counts,
        "columns": ["priority", "repeat", "delta"],
        "by_word": eligible,
        "mean": interval(np.array(list(eligible.values()))),
    }


def run():
    data = np.load(OUT / "proposals.npz")
    methods = data["methods"].tolist()
    fields = np.unpackbits(data["fields"], axis=-1).astype(bool)
    queries = list(zip(map(int, data["ids"]), map(str, data["names"]), strict=True))
    assert len(set(queries)) == len(queries) == len(fields)
    labels = defaultdict(dict)
    names = set()
    for uid, word, mask in masks({i for i, _ in queries}, category_names=names):
        labels[uid][word] = mask
    buckets = {k: [] for k in ["all", "small", "medium", "large"]}
    hits = np.zeros(len(fields), bool)
    records = []
    for i, ((uid, w), variants) in enumerate(zip(queries, fields, strict=True)):
        if w not in labels[uid]:
            continue
        hits[i] = True
        truth = labels[uid][w]
        others = [m for name, m in labels[uid].items() if name != w]
        n = int(truth.sum())
        group = "small" if n < 64 else "medium" if n < 256 else "large"
        extra = np.array([compare(v, truth, others) for v in variants])
        values = np.column_stack(
            [measure(truth, variants), boundary_f1(truth, variants), extra[:, 1:]]
        )
        assert np.array_equal(values[:, 0], extra[:, 0])
        for key in ["all", group]:
            buckets[key].append([uid, w, values.tolist()])
        records.append([uid, w, n, len(others), values.tolist()])
    report = {
        "columns": COLUMNS
        + ["best_other", "other_wins", "under_tenth", "log2_area_ratio"],
        "methods": methods,
        "proposed": len(queries),
        "photos": len(set(data["ids"])),
        "words": len(set(data["names"])),
        "presence": presence(data["names"], data["speech"], names, hits),
    }
    print("presence", len(report["presence"]["by_word"]), report["presence"]["mean"])
    for key, rows in buckets.items():
        d = report[key] = summarize(rows, methods)
        print(key, d["photos"], d["pairs"], d["words"])
        for k in methods:
            print(
                k,
                np.array(d["all"][k])[:, 0].round(4),
                np.array(d["delta"][k])[[0, 6]].round(4),
                flush=True,
            )
    (OUT / "localization.json").write_text(json.dumps(report, indent=1) + "\n")
    (OUT / "matches.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
