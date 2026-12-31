"""Join the sealed location and mixture hashes and compare target and rival mass."""

import json
from collections import defaultdict

import numpy as np

from discovery.hidden import interval
from distinctive.data import CACHE as SOURCE
from distinctive.data import ROOT as PRIOR
from provenance.evaluate import PANELS, votes
from provenance.trace import digest

from .data import CACHE, METHODS, ROOT


def summary(records):
    reports = {}
    for panel in PANELS:
        rows = []
        for poses in records.values():
            draws = [r[panel] for r in poses]
            if sum(draws):
                rows.append(
                    np.average([p["mix"] for p in poses], axis=0, weights=draws)
                )
        a = np.stack(rows)
        change = interval(a[:, [-1]] - a[:, :-1])
        reports[panel] = {
            "terms": len(rows),
            "means": interval(a),
            "gain": change,
            "passed": all(row[0][1] > 0 and row[1][2] < 0 for row in change),
        }
    return reports


def run():
    from knowledge.grounding import masks

    traces = json.loads((ROOT / "trace.json").read_bytes())
    maps = json.loads((PRIOR / "maps.json").read_bytes())
    assert traces["methods"] == METHODS and len(traces["terms"]) == 64
    ids = {
        int(uid)
        for w in traces["terms"]
        for row in maps[w]["distinctive"]
        for uid in row["source_ids"]
    }
    labels = defaultdict(dict)
    for uid, w, truth in masks(ids):
        labels[str(uid)][w] = truth
    records = defaultdict(list)
    for w, rows in traces["terms"].items():
        for obs, m in zip(rows, maps[w]["distinctive"], strict=True):
            with np.load(SOURCE / "maps" / m["file"]) as f:
                sites, bindings, regions = f["sites"], f["labels"], f["shares"]
            assert digest(sites, bindings, regions) == m["hash"]
            with np.load(CACHE / obs["file"]) as f:
                q = f["weights"]
            assert digest(q) == obs["hash"]
            assert (
                q.shape == (4, 3, m["pixels"])
                and (q > 0).all()
                and (q.sum(1) == 65535).all()
            )
            weights = [regions[:, bindings - 1], *list(q.astype(float) / 65535)]
            values = [
                votes(w, m["source_ids"], sites, s, labels)[8:12].tolist()
                for s in weights
            ]
            records[w].append(
                {
                    "mix": values,
                    "poses": 1,
                    "singles": m["singles"],
                    "pairs": m["pairs"],
                }
            )
    out = summary(records)
    out.update(
        columns=["target", "another", "neither", "unknown"],
        methods=METHODS,
        records=records,
    )
    (ROOT / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    for panel in PANELS:
        print(
            panel,
            np.array(out[panel]["means"])[:, :, 0].round(4),
            out[panel]["passed"],
            flush=True,
        )
    print("changes", np.array(out["poses"]["gain"])[:, :2].round(5))


if __name__ == "__main__":
    run()
