"""Test a photometric visibility program on the original MOVi-E edits."""

import json
from pathlib import Path

import cv2
import numpy as np

from . import appearance
from . import view3d as v
from .occlusion_movi import FRAMES
from .return_eval import episodes
from .shield_eval import CACHE, OUT
from .shield_replay import load
from .shield_report import paired, rank

DEST = Path("run/motion_appearance.json")
TIMES = np.array(FRAMES)[list(v.SOURCE)]
LIMIT = {
    "prior": 0.04,
    "linear": -35,
    "strict": -25,
    "nearest": -22,
    "average": -23,
    "fixed": -33,
    "center": -35,
    "rotated": -35,
}


def compile_codes(images, src, o, r, commands):
    return [
        appearance.observe(images, src, o, r, t["path"], t["click"]) for t in commands
    ]


def decision(row, codes):
    query = FRAMES[row["view"]]
    code = codes[row["query"]]
    d = appearance.errors(code["search"], TIMES, query)
    rotated = (
        np.roll(np.frombuffer(bytes.fromhex(code["search"]), np.uint8), 4)
        .tobytes()
        .hex()
    )
    return {
        "prior": row["scores"]["combined"],
        "linear": -d["linear"],
        "strict": -d["linear"],
        "nearest": -d["nearest"],
        "average": -d["mean"],
        **{
            key: -appearance.errors(c, TIMES, query)["linear"]
            for key, c in (
                ("fixed", code["fixed"]),
                ("center", code["center"]),
                ("rotated", rotated),
            )
        },
    }


def summarize(rows, detail):
    y = np.array([row["visible"] for row in rows], bool)
    pairs = episodes(rows)
    local = np.array([row["base"]["local"] for row in rows])
    peak = np.array([row["base"]["peak"] for row in rows])
    counts = {
        "episodes": len(pairs),
        "visible": int(y.sum()),
        "hidden": int((~y).sum()),
    }
    scores = {}
    for name, cut in LIMIT.items():
        values = np.array([row["evidence"][name] for row in rows])
        show = values >= cut
        hit = show & (local >= 8)
        quiet = ~show | (peak < 8)
        stats = rank(y, values)
        if y.any():
            stats.update(hit=float(hit[y].mean()), recall=float(show[y].mean()))
        if (~y).any():
            stats.update(
                quiet=float(quiet[~y].mean()), reject=float((~show[~y]).mean())
            )
        if y.any() and (~y).any():
            stats["balanced"] = (stats["hit"] + stats["quiet"]) / 2
        successes = sum(bool(quiet[a] and hit[b]) for a, b in pairs)
        if pairs:
            stats["success"] = successes / len(pairs)
        counts[name] = {"success": successes}
        for key, field in (("nearer", "nearer_mask"), ("moving", "dynamic_mask")):
            mask = np.array(
                [detail[field][v.TARGET.index(t["view"])][t["query"]] for t in rows],
                bool,
            )
            counts[key] = int(mask.sum())
            counts[name][key] = int(quiet[mask].sum())
        scores[name] = stats
    return counts, scores


def run(rec, images, src, o, r):
    codes = compile_codes(images, src, o, r, rec["commands"])
    rows = [{**row, "evidence": decision(row, codes)} for row in rec["rows"]]
    counts, scores = summarize(rows, rec["detail"])
    return {
        "key": rec["key"],
        "id": rec["id"],
        "codes": codes,
        "counts": counts,
        "scores": scores,
        "rows": [
            {"query": row["query"], "view": row["view"], "scores": row["evidence"]}
            for row in rows
        ],
    }


def aggregate(records):
    n = [a["counts"] for a in records]
    counts = {
        k: sum(x[k] for x in n)
        for k in ("visible", "hidden", "episodes", "nearer", "moving")
    }
    counts.update({m: {k: sum(x[m][k] for x in n) for k in n[0][m]} for m in LIMIT})
    measures = sorted(set().union(*(a["scores"]["prior"] for a in records)))
    means = {}
    tests = {}
    for m in LIMIT:
        cases = [a["scores"] for a in records]
        means[m] = {
            k: float(np.mean([s[m][k] for s in cases if k in s[m]])) for k in measures
        }
        if m != "linear":
            tests[m] = {
                k: paired([s["linear"][k] - s[m][k] for s in cases if k in s[m]])
                for k in measures
            }
    return {
        "scenes": len(records),
        "counts": counts,
        "means": means,
        "linear_minus": tests,
    }


def write(records, dest):
    summary = aggregate(records)
    dest.write_text(
        json.dumps(
            {"cuts": LIMIT, "summary": summary, "scenes": records},
            allow_nan=False,
            indent=1,
        )
        + "\n"
    )
    print(summary["counts"])
    for m, s in summary["means"].items():
        print(m, " ".join(f"{k} {x:.3f}" for k, x in s.items()))
    for m, s in summary["linear_minus"].items():
        print(
            "vs",
            m,
            " ".join(
                f"{k} {x['mean']:.3f} [{x['ci'][0]:.3f},{x['ci'][1]:.3f}]"
                for k, x in s.items()
            ),
        )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    inputs = [a for a in json.loads(OUT.read_text())["scenes"] if a["domain"] == "movi"]
    assert len(inputs) == 31
    records = []
    for rec in inputs:
        scene, o, r, cams = load(rec)
        with np.load(CACHE / (rec["key"] + ".npz")) as data:
            rgb = data["rgb"][list(v.SOURCE)]
        records.append(run(rec, rgb, [cams[j] for j in v.SOURCE], o, r))
    write(records, DEST)
