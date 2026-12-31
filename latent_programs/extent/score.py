"""Score the frozen predictions. Only this step accesses category names and polygons."""

import json
from collections import defaultdict

import numpy as np

from contours.score import measure
from seams.distractors import compare
from seams.score import COLUMNS, boundary_f1, summarize

from .data import ROOT
from .propose import METHODS
from .spread import METHODS as SPREAD

FIELDS = COLUMNS + [
    "best_other",
    "other_wins",
    "under_tenth",
    "log2_ratio",
    "absolute_log2",
]


def forecast(rows):
    errors = []
    for uid, w, p, y in rows:
        mae = abs(np.array(p) - np.array(y)[:, None]).mean(0)
        errors.append([uid, w, mae[:, None]])
    if not errors:
        return {"photos": 0}
    out = summarize(errors, SPREAD)
    out["records"] = sum(len(x[2]) for x in rows)
    return out


def report(rows, forecasts):
    groups = defaultdict(list)
    for uid, w, n, scores in rows:
        item = (uid, w, scores)
        groups["all"].append(item)
        groups["small" if n < 64 else "medium" if n < 256 else "large"].append(item)
    tables = {k: summarize(v, METHODS) for k, v in groups.items()}
    grouped = forecast(forecasts)
    small = tables["small"]["delta"]["structure"]
    overall = tables["all"]["delta"]
    size = small[0][1] > 0 and small[6][2] < 0 and overall["structure"][0][1] > -0.005
    learning = (
        all(overall[k][0][1] > 0 for k in ("constant", "input"))
        and bool(grouped["photos"])
        and all(grouped["delta"][k][0][2] < 0 for k in SPREAD[:-1])
    )
    return {
        "columns": FIELDS,
        "methods": METHODS,
        "graph": tables,
        "spread": grouped,
        "constraint_pass": size,
        "learning_pass": learning,
    }


def run():
    from knowledge.grounding import masks

    with np.load(ROOT / "proposals.npz") as pred:
        assert pred["methods"].tolist() == METHODS
        entries = list(zip(map(int, pred["ids"]), map(str, pred["names"]), strict=True))
        arrays = np.unpackbits(pred["fields"], axis=-1).astype(bool)
    labels = defaultdict(dict)
    ids = {uid for uid, _ in entries}
    for uid, name, truth in masks(ids):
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
    out = report(records, json.loads((ROOT / "forecasts.json").read_bytes()))
    out.update(
        proposed=len(entries), photos=len(ids), terms=len(set(w for _, w in entries))
    )
    (ROOT / "matches.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )
    (ROOT / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, r in out["graph"].items():
        print(
            k,
            r["photos"],
            r["pairs"],
            np.array(r["delta"]["structure"])[[0, 6]].round(5),
        )
    print(out["constraint_pass"], out["learning_pass"], out["spread"])


if __name__ == "__main__":
    run()
