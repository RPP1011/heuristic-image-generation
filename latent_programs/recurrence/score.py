"""Evaluate frozen fields and masks. Nothing here is imported by the learner."""

import json
from collections import defaultdict

import numpy as np

from contours.score import measure
from seams.distractors import compare
from seams.score import COLUMNS, boundary_f1, summarize

from .data import ROOT
from .response import METHODS

FIELDS = COLUMNS + ["best_other", "other_wins", "under_tenth", "log2_area_ratio"]


def auc(scores, yes, no):
    assert not (yes & no).any() and yes.any() and no.any()
    a = scores[yes]
    b = np.sort(scores[no])
    r = b.searchsorted(a, side="left") + b.searchsorted(a, side="right")
    return float(r.mean() / (2 * len(b)))


def summarize_field(rows):
    return summarize(
        [(uid, w, [[v] for v in vals]) for uid, w, vals in rows], METHODS[1:]
    )


def report(records):
    regions = {k: [] for k in ["all", "small", "medium", "large"]}
    background = []
    rival = []
    for uid, w, area, vals, plain, dual in records:
        key = "small" if area < 64 else "medium" if area < 256 else "large"
        for g in ("all", key):
            regions[g].append((uid, w, vals))
        background.append((uid, w, plain))
        if dual is not None:
            rival.append((uid, w, dual))
    scores = {key: summarize(rows, METHODS) for key, rows in regions.items()}
    all_cells = summarize_field(background)
    competition = summarize_field(rival)
    gain = scores["all"]["delta"]["previous"]
    return {
        "columns": FIELDS,
        "methods": METHODS,
        "response_methods": METHODS[1:],
        "graph": scores,
        "unpointed": all_cells,
        "versus_named": competition,
        "graph_gain": gain[0][1] > 0 and gain[6][2] < 0,
        "transfer": all(competition["delta"][m][0][1] > 0 for m in METHODS[1:3]),
    }


def run():
    from knowledge.grounding import masks

    with np.load(ROOT / "proposals.npz") as pred:
        assert pred["methods"].tolist() == METHODS
        queries = list(zip(map(int, pred["ids"]), map(str, pred["names"]), strict=True))
        assert len(set(queries)) == len(queries)
        response = pred["heat"]
        fields = np.unpackbits(pred["fields"], axis=-1).astype(bool)
    requested = defaultdict(set)
    labels = defaultdict(dict)
    for uid, w in queries:
        requested[uid].add(w)
    for uid, w, m in masks(set(requested)):
        labels[uid][w] = m
    records = []
    for (uid, w), heat, views in zip(queries, response, fields, strict=True):
        if w not in labels[uid]:
            continue
        truth = labels[uid][w]
        others = [m for k, m in labels[uid].items() if k != w]
        rivals = [labels[uid][k] for k in requested[uid] if k != w and k in labels[uid]]
        negative = np.logical_or.reduce(rivals) if rivals else np.zeros_like(truth)
        extra = np.array([compare(v, truth, others) for v in views])
        vals = np.column_stack(
            [measure(truth, views), boundary_f1(truth, views), extra[:, 1:]]
        )
        assert np.array_equal(vals[:, 0], extra[:, 0])
        plain = [auc(h, truth, ~truth) for h in heat]
        dual = None
        if (negative & ~truth).any() and (truth & ~negative).any():
            dual = [auc(h, truth & ~negative, negative & ~truth) for h in heat]
        records.append([uid, w, int(truth.sum()), vals.tolist(), plain, dual])
    scores = report(records)
    scores.update(
        proposed=len(queries),
        photos=len(requested),
        terms=len({w for _, w in queries}),
    )
    (ROOT / "matches.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )
    (ROOT / "results.json").write_text(json.dumps(scores, indent=1) + "\n")
    for k, d in scores["graph"].items():
        print(
            k,
            d["photos"],
            d["pairs"],
            np.array(d["delta"]["previous"])[[0, 6]].round(5),
        )
    for k in ["unpointed", "versus_named"]:
        print(k, scores[k])


if __name__ == "__main__":
    run()
