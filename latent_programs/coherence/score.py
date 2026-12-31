"""Score the frozen predictions. Only this step accesses category names and polygons."""

import json
from collections import defaultdict

import numpy as np

from contours.score import measure
from extent.score import FIELDS
from seams.distractors import compare
from seams.score import boundary_f1, summarize

from .data import ROOT
from .support import METHODS


def report(rows):
    groups = defaultdict(list)
    for uid, w, n, scores in rows:
        item = (uid, w, scores)
        groups["all"].append(item)
        groups["small" if n < 64 else "medium" if n < 256 else "large"].append(item)
    tables = {k: summarize(v, METHODS) for k, v in groups.items()}
    delta = tables["all"]["delta"]
    previous = delta["previous"]
    return {
        "columns": FIELDS,
        "methods": METHODS,
        "graph": tables,
        "localization_pass": previous[0][1] > 0
        and previous[1][1] > 0
        and previous[6][2] < 0,
        "competition_pass": all(delta[k][0][1] > 0 for k in ["alone", "shifted"]),
    }


def run():
    from knowledge.grounding import masks

    from .attribution import evaluate, trace_ids

    with np.load(ROOT / "predictions.npz") as pred:
        assert pred["methods"].tolist() == METHODS
        entries = list(zip(map(int, pred["ids"]), map(str, pred["names"]), strict=True))
        arrays = np.unpackbits(pred["fields"], axis=-1).astype(bool)
    labels = defaultdict(dict)
    ids = {uid for uid, _ in entries}
    maps = json.loads((ROOT / "maps.json").read_bytes())
    train = trace_ids(maps)
    assert not train & ids
    for uid, name, truth in masks(ids | train):
        labels[uid][name] = truth
    records = []
    for (uid, w), views in zip(entries, arrays, strict=True):
        if w not in labels[uid]:
            continue
        truth = labels[uid][w]
        rivals = [x for k, x in labels[uid].items() if k != w]
        extra = np.array([compare(v, truth, rivals) for v in views])
        values = np.column_stack(
            [
                measure(truth, views),
                boundary_f1(truth, views),
                extra[:, 1:],
                abs(extra[:, -1]),
            ]
        )
        assert np.array_equal(values[:, 0], extra[:, 0])
        records.append([uid, w, int(truth.sum()), values.tolist()])
    out = report(records)
    out.update(
        proposed=len(entries),
        photos=len(ids),
        terms=len({w for _, w in entries}),
        missing=len(entries) - len(records),
        unmatched_terms=sorted({w for _, w in entries} - {w for _, w, _, _ in records}),
    )
    (ROOT / "matches.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )
    (ROOT / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["localization_pass"], out["competition_pass"], out["missing"])
    for k, r in out["graph"].items():
        print(
            k,
            r["photos"],
            r["pairs"],
            np.array(r["delta"]["previous"])[[0, 1, 6]].round(5),
        )
    evaluate(maps, {str(i): d for i, d in labels.items() if i in train})


if __name__ == "__main__":
    run()
