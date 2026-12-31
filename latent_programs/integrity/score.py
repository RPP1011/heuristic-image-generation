"""Join evaluation-only masks to frozen source rankings and actual sampling traces."""

from collections import defaultdict

import numpy as np
import orjson

from claims.data import PANELS
from claims.data import ROOT as PREVIOUS
from claims.score import region
from consensus.fusion import Q
from discovery.hidden import interval
from discovery.review import SET
from distinctive.attribution import report, trace_ids
from knowledge.grounding import masks
from paths import rivals
from provenance.evaluate import votes
from provenance.trace import digest

from .data import CACHE, GROUPS, METHODS, ROOT, SHIFT

METRICS = ["iou", "precision", "recall", "other", "missing", "strict"]


def save(name, values):
    (ROOT / (name + ".json")).write_bytes(
        orjson.dumps(values, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n"
    )


def read(p):
    return orjson.loads(p.read_bytes())


def outcomes(m, w, maps):
    if w not in maps:
        return [0, 0, 0, 0, 1, 0]
    target = maps[w]
    other = np.logical_or.reduce(list(maps.values())) & ~target
    r = region(m, target, other)
    return [*r, 0, int(min(r[1:3]) >= 0.75 and r[3] <= 0.1)]


def measurements(name, labels):
    raw = defaultdict(dict)
    with np.load(PREVIOUS / (name + ".npz")) as f, np.load(ROOT / (name + ".npz")) as v:
        for k in ("ids", "words"):
            np.testing.assert_array_equal(f[k], v[k])
        for uid, w, m, s in zip(
            f["ids"].tolist(),
            f["words"].tolist(),
            np.unpackbits(f["masks"][:, 1], axis=-1).astype(bool),
            v["scores"],
            strict=True,
        ):
            if w in SET["words"]:
                assert uid not in raw[w]
                raw[w][uid] = [outcomes(m, w, labels[uid]), s.tolist()]
    return raw


def paired(values, methods):
    v = np.stack(values)
    delta = np.asarray(interval(v[:, [-1]] - v[:, :-1]))
    return {
        "terms": len(v),
        "metrics": METRICS,
        "methods": methods,
        "means": interval(v),
        "last_minus_others": delta.tolist(),
        "passes": bool((delta[:, 0, 1] > 0).all()),
    }


def quarter(raw, known):
    values = []
    n = selected = 0
    decisions = {}
    for w, terms in sorted(raw.items()):
        pool = [k for k in terms if not known or not terms[k][0][4]]
        if not pool:
            continue
        n += len(pool)
        take = (len(pool) + 3) // 4
        selected += take
        rows = []
        decisions[w] = []
        for i in range(len(METHODS)):
            ids = sorted(pool, key=lambda k, i=i: (-terms[k][1][i], int(k)))[:take]
            decisions[w].append(ids)
            rows.append(np.mean([terms[k][0] for k in ids], 0))
        values.append(rows)
    return {
        **paired(values, METHODS),
        "n": n,
        "selected": selected,
        "decisions": decisions,
    }


def choose(split):
    sources = [
        read(path / (split + "-sources.json")) for path in (PREVIOUS, SHIFT, ROOT)
    ]
    return {
        w: [
            [p["sources"][0] for p in sources[0][w]],
            [p["shape_only"][0] for p in sources[-1][w]],
            *[[p["sources"][0] for p in a[w]] for a in sources[1:]],
        ]
        for w in sources[0]
    }


def leaders(raw, choices, known):
    values = []
    counts = []
    for w, lists in sorted(choices.items()):
        ids = [
            j
            for j in zip(*lists, strict=True)
            if not known or all(not raw[w][k][0][4] for k in j)
        ]
        if ids:
            values.append(np.mean([[raw[w][k][0] for k in j] for j in ids], 0))
            counts.append(len(ids))
    return {
        **paired(values, ["previous", "shape", "shifted", "aligned"]),
        "n": sum(counts),
    }


def exposure(choices):
    row = []
    for v in choices.values():
        sets = [set(q) for q in v]
        n = len(v[0])
        row.append(
            [
                [len(a), len(sets[0] - a) / n, float(np.mean(np.array(v[0]) != q))]
                for a, q in zip(sets, v, strict=True)
            ]
        )
    return {
        "fields": ["distinct", "new_fraction", "changed_index"],
        "methods": ["previous", "shape", "shifted", "aligned"],
        "means": interval(np.stack(row)),
    }


def poses(traces, labels):
    old = read(PREVIOUS / "evaluation.json")
    records = {}
    for w, previous in old.items():
        r = records[w] = {"previous": previous["regrouped"]}
        for key in GROUPS[1:]:
            r[key] = []
            for t in traces[w][key]:
                with np.load(CACHE / "maps" / t["file"]) as f:
                    sites, coeff = f["sites"], f["coeff"]
                assert digest(sites, coeff) == t["hash"] and digest(coeff) == t["bands"]
                assert (
                    (coeff.sum(1) == Q).all()
                    and coeff.min() > 0
                    and coeff.max() <= Q * 0.65
                )
                values = [
                    votes(w, t["source_ids"], sites, v / Q, labels).tolist()
                    for v in coeff
                ]
                r[key].append(
                    {
                        "values": values[0],
                        "bands": [v[8:12] for v in values],
                        "poses": 1,
                        "singles": t["singles"],
                        "pairs": t["pairs"],
                    }
                )
    return records


def run():
    traces = read(ROOT / "maps.json")
    needed = trace_ids(traces)
    for name in ["sources", *PANELS]:
        with np.load(ROOT / (name + ".npz")) as f:
            needed.update(map(int, f["ids"]))
    labels = defaultdict(dict)
    for uid, w, m in masks(needed):
        labels[str(uid)][w] = m
    for name in PANELS:
        rows = measurements(name, labels)
        save(name + "-rows", rows)
        d = {key: quarter(rows, i) for i, key in enumerate(["all", "known"])}
        save(name + "-scores", d)
        print(
            name,
            d["all"]["passes"],
            d["all"]["n"],
            np.round(np.array(d["all"]["means"])[:, :, 0], 4),
            flush=True,
        )
    rows = measurements("sources", labels)
    save("source-rows", rows)
    choices = choose("base")
    out = {
        key: leaders(rows, choices, i) for i, key in enumerate(["all", "common_known"])
    }
    for split in ("base", "lessons"):
        picks = choose(split)
        out[split] = {"ids": picks, "exposure": exposure(picks)}
    save("leaders", out)
    print(
        "leaders",
        out["all"]["passes"],
        np.round(np.array(out["all"]["means"])[:, :, 0], 4),
        flush=True,
    )
    records = poses(traces, labels)
    save("evaluation", records)
    result = report(records, traces, methods=GROUPS)
    save("audit", result)
    for key, v in result["poses"].items():
        print(key, np.round(np.array(v["means"])[[8, 9, 11, 15], 0], 4), flush=True)
    breakdown = rivals.classify(
        traces, labels, evaluation=records, folders=[(key, CACHE) for key in GROUPS[1:]]
    )
    prior = read(PREVIOUS / "rival-rows.json")
    breakdown = {"previous": prior["regrouped"], **breakdown}
    save("rival-rows", breakdown)
    save("rivals", rivals.summary(breakdown))


if __name__ == "__main__":
    run()
