"""Paired subject-level summaries of dense and strided depth correction."""

import json

import numpy as np

from .interval_eval import EDIT, METHODS, OUT, ROOT
from .shield_report import paired


def scores(rec):
    summary = {"images": {}, "edits": {}, "geometry": {}}
    for method in METHODS:
        rows = [view["metrics"][method] for view in rec["views"]]
        summary["images"][method] = {
            k: float(np.mean([a[k] for a in rows])) for k in rows[0]
        }
        summary["images"][method]["moved"] = (
            rec["methods"][method]["changed"] / rec["codes"]
        )
    for method in EDIT:
        rows = [a[method] for a in rec["visible"]]
        if rows:
            d = {
                k: float(np.mean([row[k] for row in rows]))
                for k in ("fraction", "error", "peak", "local")
            }
            d["hit"] = float(np.mean([row["local"] >= 8 for row in rows]))
            d["missing"] = float(np.mean([row["peak"] < 8 for row in rows]))
            d["error32"] = float(np.mean([min(row["error"], 32) for row in rows]))
            summary["edits"][method] = d
    summary["geometry"] = {k: v for k, v in rec["geometry"].items() if k != "matched"}
    return summary


def comparisons(rows, tests):
    avg = {
        m: {key: float(np.mean([x[m][key] for x in rows])) for key in row}
        for m, row in rows[0].items()
    }
    differences = {}
    for a, b in tests:
        differences[f"{a}-{b}"] = {
            key: paired([t[a][key] - t[b][key] for t in rows]) for key in avg[a]
        }
    return {"means": avg, "differences": differences}


def aggregate(records):
    report = [a["scores"] for a in records]
    geometry = [a["geometry"] for a in report if a["geometry"]]
    edits = [a["edits"] for a in report if a["edits"]]
    changes = [("dense", m) for m in ("base", "stride", "shuffle")]
    return {
        "scenes": len(records),
        "codes": sum(a["codes"] for a in records),
        "moved": {m: sum(a["methods"][m]["changed"] for a in records) for m in METHODS},
        "matched": sum(a["geometry"]["matched"] for a in records),
        "clicks": sum(len(a["commands"]) for a in records),
        "visible": sum(len(a["visible"]) for a in records),
        "images": comparisons(
            [a["images"] for a in report],
            changes + [("confidence", "dense"), ("confidence", "base")],
        ),
        "geometry": comparisons(geometry, changes),
        "edits": comparisons(
            edits, [("dense", "base"), ("compact", "dense"), ("compact", "base")]
        ),
    }


def main():
    samples = []
    for split in ("real", "fresh", "unseen", "orbit"):
        for i in range(12 if split == "orbit" else 8):
            rec = json.loads((ROOT / f"{split}_{i:02d}.json").read_text())
            rec["scores"] = scores(rec)
            samples.append(rec)
    assert (
        len({a["id"] for a in samples}) == len({a["video_hash"] for a in samples}) == 36
    )
    with np.load(ROOT.parent / "return.npz") as d:
        assert not set(d["ids"]) & {a["id"] for a in samples}
        assert not set(d["sha256"]) & {a["video_hash"] for a in samples}
    result = {"shield": aggregate(samples[:24]), "orbit": aggregate(samples[24:])}
    OUT.write_text(
        json.dumps({"summary": result, "scenes": samples}, indent=1, allow_nan=False)
        + "\n"
    )
    for key, s in result.items():
        print(key, s["images"]["means"], s["edits"]["means"])


if __name__ == "__main__":
    main()
