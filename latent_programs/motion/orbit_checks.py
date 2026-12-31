"""Audit independent click replay and the effect of penalizing a missing tint."""

import json
from pathlib import Path

import cv2
import numpy as np

from . import anchor, arc_data, arc_track
from .anchor_eval import compare
from .anchor_replay import load
from .orbit_eval import CACHE, OUT


def sensitivity(records):
    keep = 0
    both = []
    for rec in records:
        metrics = {}
        visible = [
            row
            for row in rec["rows"]
            if not (
                row["scores"]["pooled"]["missing"] or row["scores"]["front"]["missing"]
            )
        ]
        keep += len(visible)
        for method in ("front", "pooled"):
            metrics[method] = {
                "common": float(
                    np.mean([row["scores"][method]["error"] for row in visible])
                ),
                "cap32": float(
                    np.mean(
                        [min(row["scores"][method]["error"], 32) for row in rec["rows"]]
                    )
                ),
            }
        both.append({"metrics": metrics})
    return {
        "projections_visible_both": keep,
        "metrics": {
            k: {
                **{
                    m: float(np.mean([r["metrics"][m][k] for r in both]))
                    for m in ("front", "pooled")
                },
                **compare(both, "pooled", "front", k),
            }
            for k in ("common", "cap32")
        },
    }


def main():
    cv2.setNumThreads(1)
    records = json.loads(OUT.read_text())["scenes"]
    audit = sensitivity(records)
    actions = 0
    with np.load(CACHE.parent / "orbit.npz") as source:
        for i, rec in enumerate(records):
            scene, o, r, cams = load(i, rec, split="orbit", cache=CACHE)
            _, high, views, _ = arc_data.read(source, i)
            for trace in rec["traces"]:
                click = np.asarray(trace["click"], dtype="f")
                front = anchor.vote(scene.base, o, r, cams[0], click)[0]
                decision = arc_track.estimates(high, views, o, r, [click], [front])[0]
                for key in ("pooled", "median", "single"):
                    assert decision[key][0] == trace["paths"][key], (
                        i,
                        key,
                        trace["click"],
                    )
                actions += 1
    audit["independent_clicks"] = actions
    print(audit)
    Path("run/motion_orbit_checks.json").write_text(
        json.dumps(audit, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
