"""Paired scene summaries of temporal rendering, support and visibility."""

import json

import numpy as np

from . import view3d as v
from .crossing_eval import CACHE, METHODS, OUT, SHIELD
from .crossing_gate import CUT
from .return_eval import episodes
from .shield_report import paired, rank


def gates(record):
    rows = record["rows"]
    y = np.array([a["visible"] for a in rows], bool)
    pairs = episodes(rows)
    result = {}
    counts = {"visible": int(y.sum()), "hidden": int((~y).sum()), "pairs": len(pairs)}
    for m, cut in CUT.items():
        x = np.array([a["risk"][m] for a in rows])
        show = x <= cut
        stats = rank(y, -x)
        hit = show & np.array([a["local"] >= 8 for a in rows], bool)
        quiet = (~show) | np.array([a["peak"] < 8 for a in rows], bool)
        if y.any():
            stats["hit"] = float(hit[y].mean())
            stats["recall"] = float(show[y].mean())
        if (~y).any():
            stats["quiet"] = float(quiet[~y].mean())
        if y.any() and (~y).any():
            stats["balanced"] = 0.5 * (stats["quiet"] + stats["hit"])
        n = sum(bool(quiet[a] and hit[b]) for a, b in pairs)
        counts[m] = {"success": n}
        if pairs:
            stats["return"] = n / len(pairs)
        for k, j in [("moving", "dynamic_mask"), ("nearer", "nearer_mask")]:
            mask = np.array(
                [
                    record["detail"][j][v.TARGET.index(a["view"])][a["query"]]
                    for a in rows
                ],
                bool,
            )
            counts[k] = int(mask.sum())
            counts[m][k] = int(quiet[mask].sum())
        result[m] = stats
    return {"counts": counts, "methods": result}


def average(frames):
    return {
        k: float(np.mean([a[k] for a in frames if k in a]))
        for k in sorted(set().union(*frames))
    }


def comparison(rows, tests):
    means = {m: average([r[m] for r in rows]) for m in rows[0]}
    diffs = {
        a + "-" + b: {
            k: paired([r[a][k] - r[b][k] for r in rows if k in r[a] and k in r[b]])
            for k in means[a]
        }
        for a, b in tests
    }
    return {"means": means, "diff": diffs}


def image_scores(records, slice_):
    metrics = [
        {m: average([f["metrics"][m] for f in rec["views"][slice_]]) for m in METHODS}
        for rec in records
    ]
    tests = [("motion", m) for m in METHODS if m != "motion"] + [
        ("time", "static"),
        ("rgb_motion", "rgb_time"),
    ]
    return comparison(metrics, tests)


def groups(records):
    items = [
        [f["group"] for f in rec["views"] if f["group"] is not None] for rec in records
    ]
    flat = [t for a in items for t in a]
    keys = (
        "initial",
        "near_initial",
        "motion",
        "fixed",
        "near_motion",
        "dynamic",
        "count",
    )
    # Charge a missing proposal zero for all rules, including in empty scenes.
    rows = [
        {k: sum(r[k] for r in a) / len(scene["views"]) for k in keys}
        for a, scene in zip(items, records, strict=True)
    ]
    return {
        "groups": len(flat),
        "eligible": len(rows),
        "queries": sum(len(scene["views"]) for scene in records),
        "dynamic": sum(x["dynamic"] for x in flat),
        "background": sum(x["instance"] <= 0 for x in flat),
        "means": average(rows),
        "diff": {
            a + "-" + b: paired([r[a] - r[b] for r in rows])
            for a, b in (
                ("motion", "fixed"),
                ("motion", "near_motion"),
                ("initial", "near_initial"),
            )
        },
    }


def aggregate(records, edit=True):
    report = {
        "n": len(records),
        "points": sum(r["points"] for r in records),
        "zero": sum(r["zero"] for r in records),
        "all": image_scores(records, slice(None)),
        "interpolation": image_scores(records, slice(3)),
        "last": image_scores(records, slice(3, None)),
        "groups": groups(records),
    }
    if edit:
        obs = [gates(rec) for rec in records]
        totals = {
            k: sum(g["counts"][k] for g in obs)
            for k in ("visible", "hidden", "pairs", "nearer", "moving")
        }
        totals.update(
            {
                m: {
                    k: sum(g["counts"][m][k] for g in obs)
                    for k in ("success", "moving", "nearer")
                }
                for m in CUT
            }
        )
        report["edits"] = {
            "counts": totals,
            **comparison(
                [t["methods"] for t in obs],
                [("crossing", m) for m in CUT if m != "crossing"],
            ),
        }
    return report


def passed(report):
    d = report["all"]["diff"]
    return all(
        d["motion-" + m]["mae"]["ci"][1] < 0 and d["motion-" + m]["ssim"]["ci"][0] > 0
        for m in ("time", "shuffle")
    )


def write(records, out, edit=True):
    report = aggregate(records, edit)
    out.write_text(
        json.dumps({"summary": report, "scenes": records}, allow_nan=False, indent=1)
        + "\n"
    )
    print(
        "pass",
        passed(report),
        "scenes",
        report["n"],
        "points",
        report["points"],
        "zero",
        report["zero"],
    )
    for field in ("all", "interpolation", "last", "edits"):
        if field not in report:
            continue
        print(field, report[field].get("counts", ""))
        for m, scores in report[field]["means"].items():
            print(m, " ".join(f"{k} {u:.5f}" for k, u in scores.items()))
        for m, d in report[field]["diff"].items():
            print(
                m,
                " ".join(
                    f"{k} {u['mean']:.5f} [{u['ci'][0]:.5f},{u['ci'][1]:.5f}]"
                    for k, u in d.items()
                    if k not in ("psnr", "center_mae")
                ),
            )
    print(report["groups"])


if __name__ == "__main__":
    inputs = [
        a for a in json.loads(SHIELD.read_text())["scenes"] if a["domain"] == "movi"
    ]
    expected = {
        a["key"]: a["hash"]
        for a in json.loads(OUT.with_name("motion_refine.json").read_text())["scenes"]
    }
    items = [json.loads((CACHE / (a["key"] + ".json")).read_text()) for a in inputs]
    assert len(items) == len({x["id"] for x in items}) == 31
    for item, previous in zip(items, inputs, strict=True):
        assert item["id"] == previous["id"] and item["hash"] == expected[item["key"]]
    write(items, OUT)
