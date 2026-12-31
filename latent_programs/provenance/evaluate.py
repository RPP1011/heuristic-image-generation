"""Audit the sealed traces. Evaluation-only masks never enter the pose replay."""

import json
from collections import defaultdict

import numpy as np

from discovery.hidden import interval

from .trace import CACHE, MODELS, ROOT, digest

COLUMNS = [
    f"{name}_{field}"
    for name in ("equal", "first", "material")
    for field in ("target", "other", "neither", "unknown")
] + ["none", "one", "two", "three", "majority", "complete", "any_matched"]
PANELS = ("poses", "singles", "pairs")


def votes(word, ids, sites, weights, labels):
    n = sites.shape[1]
    v = np.zeros((3, n), np.uint8)
    matched = 0
    for i, uid in enumerate(ids):
        available = labels.get(uid, {})
        if word not in available:
            v[i] = 3
            continue
        matched += 1
        # 0 target, 1 other, 2 unassigned (including outside), 3 unknown.
        code = np.full(1025, 2, np.uint8)
        code[:1024][np.logical_or.reduce(list(available.values())).ravel()] = 1
        code[:1024][available[word].ravel()] = 0
        v[i] = code[sites[i]]
    values = []
    for j in range(4):
        hit = v == j
        values.append([hit.mean(), hit[0].mean(), (weights * hit).sum(0).mean()])
    count = (v == 0).sum(0)
    distribution = np.bincount(count, minlength=4) / n
    return np.r_[
        np.array(values).T.ravel(),
        distribution,
        (count >= 2).mean(),
        matched == 3,
        matched > 0,
    ]


def read():
    table = json.loads((ROOT / "maps.json").read_text())
    all_ids = {
        uid
        for data in table.values()
        for k in MODELS
        for row in data[k]
        for uid in row["source_ids"]
    }
    from knowledge.grounding import masks

    labels = defaultdict(dict)
    for uid, w, mask in masks(set(map(int, all_ids))):
        labels[str(uid)][w] = mask
    records = {}
    for w, data in table.items():
        records[w] = {}
        for method in MODELS:
            rows = []
            for trace in data[method]:
                with np.load(CACHE / trace["file"]) as f:
                    sites, ids, shares = f["sites"], f["labels"], f["shares"]
                assert digest(sites, ids, shares) == trace["hash"]
                assert sites.shape == (3, trace["points"])
                values = votes(
                    w, trace["source_ids"], sites, shares[:, ids - 1], labels
                )
                rows.append(
                    {
                        "values": values.tolist(),
                        "poses": 1,
                        "singles": trace["singles"],
                        "pairs": trace["pairs"],
                    }
                )
            records[w][method] = rows
    return records


def summarize(records, panel, complete=False):
    by_method = {}
    counts = {}
    for method in MODELS:
        by_term = {}
        n = 0
        for word, data in records.items():
            rows = [
                r
                for r in data[method]
                if r[panel] and (not complete or r["values"][-2])
            ]
            if rows:
                mass = [r[panel] for r in rows]
                n += sum(mass)
                by_term[word] = np.average(
                    [r["values"] for r in rows], axis=0, weights=mass
                )
        by_method[method] = by_term
        counts[method] = {
            "terms": len(by_term),
            "appearances": n,
            "means": interval(np.stack(list(by_term.values()))),
        }
    common = sorted(set.intersection(*[set(d) for d in by_method.values()]))
    comparison = np.stack(
        [by_method["regrouped"][w] - by_method["fixed"][w] for w in common]
    )
    counts["difference"] = {"terms": len(common), "means": interval(comparison)}
    return counts


def report(records):
    return {
        "fields": COLUMNS,
        **{p: summarize(records, p) for p in PANELS},
        "all_three_matched": {p: summarize(records, p, True) for p in PANELS},
    }


if __name__ == "__main__":
    records = read()
    d = report(records)
    (ROOT / "evaluation.json").write_text(json.dumps(records, indent=1) + "\n")
    (ROOT / "results.json").write_text(json.dumps(d, indent=1) + "\n")
    print(COLUMNS)
    for section in [d, d["all_three_matched"]]:
        for p in PANELS:
            for method, r in section[p].items():
                print(
                    p,
                    method,
                    r["terms"],
                    r.get("appearances"),
                    np.array(r["means"])[:, 0].round(3),
                )
