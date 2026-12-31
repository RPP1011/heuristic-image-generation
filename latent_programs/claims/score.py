"""Only this evaluation joins COCO category masks to frozen claims and pose traces."""

import json
from collections import defaultdict

import numpy as np
import orjson

from consensus.data import ROOT as OLD
from consensus.fusion import Q
from discovery.hidden import interval
from discovery.review import SET
from distinctive.attribution import report, trace_ids
from knowledge.grounding import masks
from paths import rivals
from provenance.evaluate import votes
from provenance.trace import digest
from recurrence.score import auc

from .data import CACHE, FIXED, GROUPS, METHODS, PANELS, ROOT


def write(name, what):
    (ROOT / (name + ".json")).write_bytes(
        orjson.dumps(what, option=orjson.OPT_INDENT_2) + b"\n"
    )


def region(mask, target, rival):
    tp = int((mask & target).sum())
    return [
        tp / int((mask | target).sum()),
        tp / max(1, int(mask.sum())),
        tp / int(target.sum()),
        int((mask & rival).sum()) / max(1, int(mask.sum())),
    ]


def retained(field, inside, target):
    locations = np.flatnonzero(inside)
    n = (3 * len(locations) + 3) // 4
    ids = locations[np.argsort(-field.ravel()[locations], kind="stable")[:n]]
    return float(target.ravel()[ids].mean())


def evaluate(split, labels):
    rows = []
    with np.load(ROOT / (split + ".npz")) as f:
        assert f["methods"].tolist() == METHODS
        for uid, w, terms, bits, fields in zip(
            f["ids"].tolist(),
            f["words"].tolist(),
            f["terms"],
            f["masks"],
            f["scores"],
            strict=True,
        ):
            inside, after, _ = np.unpackbits(bits, axis=-1).astype(bool)
            changed = not np.array_equal(inside, after)
            has = bool(terms[1])
            target = labels[uid].get(w) if w in SET["words"] else None
            stats = matched = None
            area = 0
            if target is not None:
                area = int(target.sum())
                rival = np.logical_or.reduce(list(labels[uid].values())) & ~target
                stats = [region(b, target, rival) for b in (inside, after)]
                yes = inside & target
                no = inside & rival
                if has and yes.any() and no.any():
                    matched = [
                        [retained(x, inside, target), auc(x, yes, no)] for x in fields
                    ]
            rows.append([uid, w, has, changed, area, stats, matched])
    return rows


def grouped(rows):
    groups = defaultdict(list)
    for uid, values in rows:
        groups[uid].append(values)
    x = np.stack([np.mean(v, 0) for _, v in sorted(groups.items())])
    return {
        "n": len(rows),
        "photos": len(groups),
        "means": interval(x),
        "delta": interval(x[:, [-1]] - x[:, :-1]),
    }


def comparison(rows):
    data = {
        "methods": METHODS,
        "total": len(rows),
        "outside_vocabulary": sum(r[1] not in SET["words"] for r in rows),
        "no_rival": sum(not r[2] for r in rows),
        "unchanged": sum(not r[3] for r in rows),
        "unmatched": sum(r[1] in SET["words"] and not r[4] for r in rows),
    }
    data["test"] = grouped([(r[0], r[6]) for r in rows if r[6] is not None])
    data["test"]["columns"] = ["precision_at_three_quarters", "vs_other_auc"]
    data["test"]["passes"] = (
        (np.array(data["test"]["delta"])[:, :, 1] > 0).all(0).tolist()
    )
    data["extent"] = {"columns": ["iou", "precision", "recall", "other"]}
    for label, start, end in [
        ("all", 1, 1025),
        ("small", 1, 64),
        ("medium", 64, 256),
        ("large", 256, 1025),
    ]:
        summary = grouped([(r[0], r[5]) for r in rows if start <= r[4] < end])
        x = summary["delta"][0]
        summary["pass"] = (
            x[0][1] > 0 and x[1][1] > 0 and x[2][1] > -0.02 and x[3][2] < 0
        )
        data["extent"][label] = summary
    return data


def poses(traces, labels):
    base = json.loads((OLD / "evaluation.json").read_bytes())
    data = {}
    for w, old in base.items():
        methods = data[w] = {"previous": old["isolated"]}
        for key in GROUPS[1:]:
            method = methods[key] = []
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
                method.append(
                    {
                        "values": values[0],
                        "bands": [v[8:12] for v in values],
                        "poses": 1,
                        "singles": t["singles"],
                        "pairs": t["pairs"],
                    }
                )
    return data


def audit(records, traces):
    out = report(records, traces, methods=GROUPS)
    for key in GROUPS[1:]:
        result = out["poses"][key + "-previous"]
        result["pass_all"] = result["passed"] and result["means"][15][1] >= 0
    for split in ("base", "lessons"):
        data = [
            json.loads((folder / (split + "-sources.json")).read_bytes())
            for folder in [OLD, FIXED, ROOT]
        ]
        differences = []
        for w, rows in data[0].items():
            entries = []
            for a, b, c in zip(rows, data[1][w], data[2][w], strict=True):
                assert a["sources"] == b["sources"] and a["mirror"] == b["mirror"]
                entries.append(
                    [
                        int(a["sources"][0] != c["sources"][0]),
                        len(set(a["sources"]) - set(c["sources"])),
                        a["area"],
                        b["area"],
                        c["area"],
                    ]
                )
            differences.append(np.mean(entries, 0))
        out[split] = {
            "columns": [
                "changed_first",
                "replaced",
                "area_previous",
                "area_fixed",
                "area_regrouped",
            ],
            "means": interval(np.stack(differences)),
        }
    return out


def run():
    traces = orjson.loads((ROOT / "maps.json").read_bytes())
    needed = trace_ids(traces)
    for name in PANELS:
        with np.load(ROOT / (name + ".npz")) as f:
            needed.update(map(int, f["ids"]))
    labels = defaultdict(dict)
    for uid, w, mask in masks(needed):
        labels[str(uid)][w] = mask
    for name in PANELS:
        rows = evaluate(name, labels)
        write(name + "-rows", rows)
        results = comparison(rows)
        write(name + "-scores", results)
        print(
            name,
            results["test"]["n"],
            np.round(np.array(results["test"]["means"])[:, :, 0], 4),
            np.round(np.array(results["extent"]["all"]["delta"])[0, :, 0], 4),
            flush=True,
        )
    records = poses(traces, labels)
    (ROOT / "evaluation.json").write_bytes(orjson.dumps(records) + b"\n")
    a = audit(records, traces)
    write("audit", a)
    for k in GROUPS:
        print(
            k,
            np.round(np.array(a["poses"][k]["means"])[[8, 9, 11, 15], 0], 4),
            flush=True,
        )
    breakdown = rivals.classify(
        traces, labels, evaluation=records, folders=[(key, CACHE) for key in GROUPS[1:]]
    )
    prior = orjson.loads((rivals.ROOT / "rival-rows.json").read_bytes())
    breakdown = {"previous": prior["previous"], **breakdown}
    write("rival-rows", breakdown)
    write("rivals", rivals.summary(breakdown))


if __name__ == "__main__":
    run()
