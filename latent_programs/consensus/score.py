"""Evaluation masks enter here after the models, meshes and forecasts have been frozen."""

from collections import defaultdict

import numpy as np
import orjson

from contrastive.scale.data import ROOT as ARCHIVE
from discovery.hidden import interval
from discovery.review import SET
from distinctive.attribution import report, trace_ids
from distinctive.data import ROOT as PRIOR
from distinctive.score import COLUMNS, precision
from knowledge.grounding import masks
from provenance.evaluate import votes
from provenance.trace import digest

from .data import CACHE, FIXED, METHODS, MODELS, PANELS, ROOT
from .fusion import Q

BANDS = ["low", "medium", "fine"]


def save(name, data):
    (ROOT / (name + ".json")).write_bytes(
        orjson.dumps(data, option=orjson.OPT_INDENT_2) + b"\n"
    )


def ownership(maps, labels):
    original = orjson.loads((PRIOR / "evaluation.json").read_bytes())
    table = {w: {"previous": rows["distinctive"]} for w, rows in original.items()}
    for w, methods in table.items():
        for method in MODELS[1:]:
            entries = methods[method] = []
            for t in maps[w][method]:
                with np.load(CACHE / "maps" / t["file"]) as f:
                    sites, coeff = f["sites"], f["coeff"]
                assert digest(sites, coeff) == t["hash"] and digest(coeff) == t["bands"]
                assert (
                    np.all(coeff.sum(1) == Q)
                    and coeff.min() > 0
                    and coeff.max() <= Q * 0.65
                )
                values = [
                    votes(w, t["source_ids"], sites, q / Q, labels).tolist()
                    for q in coeff
                ]
                entries.append(
                    {
                        "values": values[0],
                        "bands": [v[8:12] for v in values],
                        "poses": 1,
                        "singles": t["singles"],
                        "pairs": t["pairs"],
                    }
                )
    return table


def diagnosis(records, meta):
    result = report(records, meta, methods=MODELS)
    detailed = {}
    for scope in ("poses", "singles", "pairs"):
        detailed[scope] = {}
        for method in MODELS:
            x = np.array(
                [
                    r["values"][8:12]
                    for q in records.values()
                    for r in q[method]
                    for _ in range(r[scope])
                ]
            )
            target, rival, _, unknown = x.T
            detailed[scope][method] = {
                "n": len(x),
                "under_half_or_equal": int((target <= 0.5).sum()),
                "under_quarter": int((target < 0.25).sum()),
                "other_greater": int((rival > target).sum()),
                "unknown_any": int((unknown > 0).sum()),
                "complete": int((unknown == 0).sum()),
                "complete_under_half_or_equal": int(
                    ((unknown == 0) & (target <= 0.5)).sum()
                ),
            }
    result["counts"] = detailed
    result["band_means"] = {
        m: dict(
            zip(
                BANDS,
                interval(
                    np.stack(
                        [
                            np.mean([r["bands"] for r in d[m]], 0)
                            for d in records.values()
                        ]
                    )
                ),
                strict=True,
            )
        )
        for m in MODELS[1:]
    }
    return result


def deformation():
    out = {}
    for m, folder in zip(MODELS[1:], (FIXED, ROOT), strict=True):
        summary = {}
        for phase in ("base", "lessons"):
            data = orjson.loads((folder / (phase + "-sources.json")).read_bytes())
            summary.update(
                {
                    w: np.mean([r["quality"] for r in rows], 0)
                    for w, rows in data.items()
                }
            )
        units = np.stack(list(summary.values()))
        out[m] = {
            "fields": ["fold_fraction", "min_triangle_area", "average_displacement"],
            "procedures": ["dense", "bounded"],
            "terms": len(units),
            "values": interval(units),
            "change": interval(units[:, 1] - units[:, 0]),
        }
    return out


def rank(rows):
    words = defaultdict(list)
    for uid, w, has_rival, scores, metrics in rows:
        words[w].append((uid, has_rival, scores, metrics))
    if not words:
        return None
    records = {}
    for w, items in sorted(words.items()):
        n = (len(items) + 3) // 4
        top = [
            sorted(items, key=lambda a, j=j: (-a[2][j], int(a[0])))[:n]
            for j in range(4)
        ]
        means = [np.mean([t[-1] for t in group], 0).tolist() for group in [items, *top]]
        records[w] = {
            "events": len(items),
            "top": [[r[0] for r in g] for g in top],
            "measurements": means,
        }
    x = np.stack([s["measurements"] for s in records.values()])
    delta = interval(x[:, [-1]] - x[:, 1:-1])
    return {
        "events": len(rows),
        "terms": len(records),
        "methods": ["all", *METHODS],
        "columns": COLUMNS,
        "missing": sorted(set(SET["words"]) - set(words)),
        "means": interval(x),
        "contrast": delta,
        "passed": all(k[0][1] > 0 and k[2][2] < 0 for k in delta),
        "records": records,
    }


def summarize(rows):
    return {
        k: rank([r for r in rows if select(r)])
        for k, select in [
            ("all", lambda _: True),
            ("matched", lambda r: not r[-1][3]),
            ("rival", lambda r: r[2]),
            ("alone", lambda r: not r[2]),
        ]
    }


def test(panel, labels):
    with (
        np.load(ARCHIVE / (panel + ".npz")) as old,
        np.load(ROOT / (panel + ".npz")) as f,
    ):
        np.testing.assert_array_equal(old["ids"], f["ids"])
        np.testing.assert_array_equal(old["names"], f["words"])
        fields = np.unpackbits(old["fields"][:, 0], axis=-1).astype(bool)
        rows = [
            [str(k), str(w), bool(c[5]), r.tolist(), precision(w, m, labels[k])]
            for k, w, c, r, m in zip(
                f["ids"], f["words"], f["cues"], f["scores"], fields, strict=True
            )
            if w in SET["words"]
        ]
    report = summarize(rows)
    save(panel + "-matches", rows)
    save(panel + "-scores", report)
    print(
        panel,
        len(rows),
        report["all"]["passed"],
        np.round(np.array(report["all"]["means"])[:, :, 0], 4),
        flush=True,
    )


def run():
    maps = orjson.loads((ROOT / "maps.json").read_bytes())
    ids = trace_ids(maps)
    seen = set(SET["train"]) | {k for ids0 in SET["lessons"].values() for k in ids0}
    assert set(map(str, ids)) <= seen
    for split in PANELS:
        with np.load(ROOT / (split + ".npz")) as f:
            assert not seen.intersection(f["ids"])
            seen.update(f["ids"])
            ids.update(map(int, f["ids"]))
    labels = defaultdict(dict)
    for k, w, m in masks(ids):
        labels[str(k)][w] = m
    for name in PANELS:
        test(name, labels)
    result = ownership(maps, labels)
    save("evaluation", result)
    d = diagnosis(result, maps)
    save("attribution", d)
    save("deformation", deformation())
    for k, v in d["poses"].items():
        print(k, np.array(v["means"])[8:10].round(5), flush=True)


if __name__ == "__main__":
    run()
