"""Trace the material and measure signed agreement across the sealed poses."""

import json
from collections import defaultdict

import numpy as np

from discovery.hidden import interval
from provenance.evaluate import COLUMNS, PANELS, votes
from provenance.trace import digest
from transport.detail import SCALES

from .data import CACHE, ROOT
from .fit import METHODS


def trace_ids(maps):
    return {
        int(uid)
        for info in maps.values()
        for rows in info.values()
        for row in rows
        for uid in row.get("source_ids", [])
    }


def read(maps, labels, *, cache=CACHE):
    records = {}
    for w, info in maps.items():
        if "file" not in info["previous"][0]:
            continue
        data = records[w] = {}
        for method, traces in info.items():
            rows = data[method] = []
            for t in traces:
                with np.load(cache / "maps" / t["file"]) as f:
                    sites, ids, shares = f["sites"], f["labels"], f["shares"]
                assert digest(sites, ids, shares) == t["hash"]
                assert sites.shape == (3, t["pixels"]) and ids.min() > 0
                values = votes(w, t["source_ids"], sites, shares[:, ids - 1], labels)
                rows.append(
                    {
                        "values": values.tolist(),
                        "poses": 1,
                        "singles": t["singles"],
                        "pairs": t["pairs"],
                    }
                )
    return records


def summarize(records, panel, complete=False, *, methods=METHODS):
    by_method = {}
    counts = {}
    for method in methods:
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
    for a, b in comparisons(methods):
        common = sorted(by_method[a].keys() & by_method[b].keys())
        diff = np.stack([by_method[b][w] - by_method[a][w] for w in common])
        limits = interval(diff)
        counts[b + "-" + a] = {
            "terms": len(common),
            "means": limits,
            "passed": limits[8][1] > 0 and limits[9][2] < 0,
        }
    return counts


def comparisons(methods=METHODS):
    a, b, c = methods
    return [(a, b), (b, c), (a, c)]


def detail(maps, *, methods=METHODS):
    result = {
        "dimensions": ["registration", "scale", "measure", "interval"],
        "registration": ["raw", "aligned"],
        "scale": SCALES,
        "measure": ["cosine", "energy"],
    }
    rows = defaultdict(dict)
    for method in methods:
        count = total = 0
        for w, info in maps.items():
            total += len(info[method])
            items = [p["detail"] for p in info[method] if p["detail"] is not None]
            count += len(items)
            if items:
                rows[method][w] = np.mean(items, 0)
        result[method] = {
            "poses": count,
            "missing": total - count,
            "terms": len(rows[method]),
            "means": interval(np.stack(list(rows[method].values()))),
        }
    for a, b in comparisons(methods):
        common = sorted(rows[a].keys() & rows[b].keys())
        delta = interval(np.stack([rows[b][w] - rows[a][w] for w in common]))
        result[b + "-" + a] = {
            "terms": len(common),
            "means": delta,
            "passed": all(r[0][1] > 0 for r in delta[1]),
        }
    return result


def report(records, maps, *, methods=METHODS):
    return {
        "fields": COLUMNS,
        **{p: summarize(records, p, methods=methods) for p in PANELS},
        "all_three_matched": {
            p: summarize(records, p, True, methods=methods) for p in PANELS
        },
        "detail": detail(maps, methods=methods),
    }


def evaluate(maps, labels):
    records = read(maps, labels)
    assert len(records) == 64
    out = report(records, maps)
    (ROOT / "evaluation.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )
    (ROOT / "attribution.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, row in out["poses"].items():
        print(k, np.array(row["means"])[8:12].round(4))
        print(np.array(out["detail"][k]["means"])[1, :, 0].round(5))
