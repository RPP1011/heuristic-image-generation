"""Join evaluation labels to the archived fields and pose samples only."""

import json
from collections import defaultdict

import numpy as np
import orjson

from contours.score import measure
from distinctive.attribution import read as trace
from distinctive.attribution import report as attribution
from distinctive.attribution import trace_ids
from extent.score import FIELDS
from recurrence.score import auc
from seams.distractors import compare
from seams.score import boundary_f1, summarize

from .data import CACHE, METHODS, PANELS, ROOT
from .fit import GROUPS


def report(records):
    groups = defaultdict(list)
    rivals = defaultdict(list)
    for uid, w, area, eligible, scores, ranking in records:
        row = (uid, w, scores)
        groups["all"].append(row)
        groups["small" if area < 64 else "medium" if area < 256 else "large"].append(
            row
        )
        if eligible:
            groups["eligible"].append(row)
        if ranking is not None:
            data = (uid, w, [[v] for v in ranking])
            rivals["all"].append(data)
            if eligible:
                rivals["eligible"].append(data)
    regions = {k: summarize(rows, METHODS) for k, rows in groups.items()}
    evidence = {k: summarize(rows, METHODS[2:]) for k, rows in rivals.items()}
    gain = regions["all"]["delta"]["previous"]

    def passes(data):
        return "eligible" in data and all(
            data["eligible"]["delta"][k][0][1] > 0 for k in ["all", "random"]
        )

    return {
        "methods": METHODS,
        "columns": FIELDS,
        "regions": regions,
        "evidence": evidence,
        "localization": gain[0][1] > 0 and gain[1][1] > 0 and gain[6][2] < 0,
        "exclusion": passes(regions),
        "transfer": passes(evidence),
    }


def score(split, labels):
    pools = orjson.loads((ROOT / (split + "-pools.json")).read_bytes())
    with np.load(ROOT / (split + ".npz")) as f:
        assert f["methods"].tolist() == METHODS
        entries = list(zip(f["ids"], f["names"], strict=True))
        fields = np.unpackbits(f["fields"], axis=-1).astype(bool)
        votes = f["heat"]
    rows = []
    for (uid, w, info), key, region, heat in zip(
        pools, entries, fields, votes, strict=True
    ):
        assert (uid, w) == key
        if not info["eligible"]:
            assert np.all(heat == heat[0]) and np.all(region[2:] == region[2])
        available = labels[uid]
        if w not in available:
            continue
        yes = available[w]
        others = [m for word, m in available.items() if word != w]
        ext = np.stack([compare(r, yes, others) for r in region])
        values = np.column_stack(
            [
                measure(yes, region),
                boundary_f1(yes, region),
                ext[:, 1:],
                abs(ext[:, -1]),
            ]
        )
        np.testing.assert_array_equal(values[:, 0], ext[:, 0])
        rival = available.get(info["rival"])
        comparisons = None
        if rival is not None and (rival & ~yes).any() and (yes & ~rival).any():
            comparisons = [auc(h, yes & ~rival, rival & ~yes) for h in heat]
        rows.append(
            [uid, w, int(yes.sum()), info["eligible"], values.tolist(), comparisons]
        )
    out = report(rows)
    out.update(
        events=len(pools),
        photos=len({k for k, w, _ in pools}),
        terms=len({w for _, w, _ in pools}),
        missing=len(pools) - len(rows),
        no_rival=sum(m["rival"] is None for _, _, m in pools),
        eligible=sum(m["eligible"] for _, _, m in pools),
    )
    (ROOT / (split + "-matches.json")).write_bytes(orjson.dumps(rows) + b"\n")
    (ROOT / (split + "-scores.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(split, len(rows), out["localization"], out["exclusion"], out["transfer"])
    for group in ("regions", "evidence"):
        for panel in ("all", "eligible"):
            if panel in out[group]:
                entry = out[group][panel]
                print(
                    group,
                    panel,
                    entry["pairs"],
                    np.array(list(entry["all"].values()))[:, 0, 0].round(5),
                )


def run():
    from knowledge.grounding import masks

    maps = orjson.loads((ROOT / "maps.json").read_bytes())
    ids = trace_ids(maps)
    training = orjson.loads((ROOT / "index.json").read_bytes())
    seen = set(training["fit"]["records"]) | set(training["lessons"]["records"])
    assert set(map(str, ids)) <= seen
    for split in PANELS:
        with np.load(ROOT / (split + ".npz")) as f:
            panel = set(f["ids"])
        assert not seen & panel
        seen.update(panel)
        ids.update(map(int, panel))
    labels = defaultdict(dict)
    for uid, w, truth in masks(ids):
        labels[str(uid)][w] = truth
    for split in PANELS:
        score(split, labels)
    records = trace(maps, labels, cache=CACHE)
    assert len(records) == 64
    out = attribution(records, maps, methods=GROUPS)
    (ROOT / "evaluation.json").write_bytes(orjson.dumps(records) + b"\n")
    (ROOT / "attribution.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["poses"].items():
        print(k, np.array(v["means"])[8:10].round(5))


if __name__ == "__main__":
    run()
