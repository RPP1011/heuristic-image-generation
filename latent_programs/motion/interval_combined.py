"""Post hoc check of compact edits on the confidence-refreshed cloud."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import locked
from . import view3d as v
from .interval_eval import OUT, ROOT, TINT, dataset, measure, select
from .interval_report import comparisons, scores


def load(rec):
    split, index = rec["key"].rsplit("_", 1)
    seq, cams, rgb, _, digest, _ = dataset(split, int(index))
    assert seq == rec["id"] and digest == rec["video_hash"]
    with np.load(ROOT / (rec["key"] + ".npz")) as f:
        o, r = f["o"], float(f["r"])
        a, b = f["base"], f["confidence"]
    for m, c in (("base", a), ("confidence", b)):
        if hashlib.sha256(c.tobytes()).hexdigest() != rec["methods"][m]["hash"]:
            raise ValueError("different scene bytes")
    return a, b, o, r, [cams[j] for j in v.SOURCE], cams, rgb


def run(rec):
    cv2.setNumThreads(1)
    _, b, o, r, src, cams, rgb = load(rec)
    ids = [select(b, o, r, src, c["path"], c["direction"])[0] for c in rec["commands"]]
    for view in rec["views"]:
        j = view["view"]
        rows = [row for row in rec["visible"] if row["view"] == j]
        base, variants = locked.draw(
            b, o, r, src, cams[j], [ids[row["query"]] for row in rows], TINT
        )
        assert (
            abs(v.metrics(rgb[j], base)["mae"] - view["metrics"]["confidence"]["mae"])
            < 1e-5
        )
        for row, edit in zip(rows, variants, strict=True):
            row["compact"] = measure(base, edit, np.array(row["target"]))
    summary = rec["scores"]["edits"]
    summary["combined"] = scores(rec)["edits"]["compact"]
    return {
        "key": rec["key"],
        "scores": summary,
        "visible": [
            {"view": row["view"], "query": row["query"], **row["compact"]}
            for row in rec["visible"]
        ],
    }


if __name__ == "__main__":
    source = json.loads(OUT.read_text())["scenes"]
    with ProcessPoolExecutor(3) as pool:
        data = list(pool.map(run, source))
    summary = {}
    for name, group in (("shield", data[:24]), ("orbit", data[24:])):
        summary[name] = comparisons(
            [x["scores"] for x in group],
            [("combined", "base"), ("combined", "compact")],
        )
        print(
            name,
            summary[name]["means"]["combined"],
            summary[name]["differences"]["combined-base"],
        )
    OUT.with_name("motion_interval_combined.json").write_text(
        json.dumps({"summary": summary, "scenes": data}, indent=1, allow_nan=False)
        + "\n"
    )
