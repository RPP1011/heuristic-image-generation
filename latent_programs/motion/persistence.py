"""Score point tracks and neighborhoods independently of discovery."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .cohesion import POINTS, STARTS, WEIGHTS
from .forecast import norm
from .parts import track
from .pilot import interval
from .source import get, scenes
from .surface import project_tracks


def score(scene, prob):
    rows = {}
    calibration = []

    def add(key, metric):
        rows.setdefault(key, []).append(metric)

    for t in STARTS:
        paths, trees = track(scene["rgb"][t - 1 : t + 5], prob)
        uv, vis, ids = project_tracks(scene, t, 4)
        moving = scene["dynamic"][ids]
        calibration.extend(
            norm(uv[0] - POINTS - scene["flow"][t, 2::4, 2::4].reshape(-1, 2))[moving]
        )
        visible = vis[-1] & moving
        for k, condition in {
            "hit": visible,
            "returned": visible & ~vis.all(0),
            "continuous": visible & vis.all(0),
        }.items():
            add(
                k,
                {
                    name: (np.floor(x[-1] / 4) == np.floor(uv[-1] / 4)).all(1)[
                        condition
                    ]
                    for name, x in paths.items()
                },
            )
        add("epe", {name: norm(x[-1] - uv[-1])[visible] for name, x in paths.items()})
        add(
            "every_step",
            {
                name: ((np.floor(x[1:] / 4) == np.floor(uv / 4)).all(2)).all(0)[
                    vis.all(0) & moving
                ]
                for name, x in paths.items()
            },
        )
        # Exclude the trivial hit on the anchor from precision. Give a singleton zero.
        idx = np.flatnonzero(moving)
        for metric in ("precision", "size", "iou"):
            result = {}
            for k, (_, _, groups) in trees.items():
                hits = np.array(
                    [np.count_nonzero(ids[groups[i]] == ids[i]) for i in idx]
                )
                size = np.array([len(groups[i]) for i in idx])
                total = np.bincount(ids)[ids[idx]]
                result[k] = {
                    "precision": (hits - 1) / np.maximum(size - 1, 1),
                    "size": size,
                    "iou": hits / (total + size - hits),
                }[metric]
            add(metric, result)
    record = {"id": scene["id"], "flow_check_px": float(np.median(calibration))}
    for key, items in rows.items():
        vals = {k: np.concatenate([item[k] for item in items]) for k in items[0]}
        n = len(next(iter(vals.values())))
        if n:
            record[key] = {"n": n, **{k: float(v.mean()) for k, v in vals.items()}}
    return record


def report(records):
    summary = {}
    for k in (
        "hit",
        "returned",
        "continuous",
        "every_step",
        "epe",
        "precision",
        "size",
        "iou",
    ):
        rows = [r[k] for r in records if k in r]
        if not rows:
            continue
        means = {
            method: float(np.mean([r[method] for r in rows]))
            for method in rows[0]
            if method != "n"
        }
        ci = {
            method: interval([r["learned"] - r[method] for r in rows])
            for method in means
            if method != "learned"
        }
        summary[k] = {
            "clips": len(rows),
            "points": sum(r["n"] for r in rows),
            "means": means,
            "paired_ci": ci,
        }
    scores = summary["hit"]["means"]
    control = max((k for k in scores if k != "learned"), key=scores.get)
    delta = scores["learned"] - scores[control]
    summary["gate"] = {
        "control": control,
        "gain": delta,
        "advance": bool(delta >= 0.02 and summary["hit"]["paired_ci"][control][0] > 0),
    }
    return summary


def main(shard):
    cv2.setNumThreads(1)
    digest = get("test", shard)
    prob = np.load(WEIGHTS)["prob"]
    rows = []
    for scene in scenes("test", shard, diagnostic=True):
        rows.append(score(scene, prob))
        print(scene["id"], rows[-1].get("hit"), flush=True)
    out = {"shard": shard, "sha256": digest, "summary": report(rows), "per_clip": rows}
    print(out["summary"])
    Path(f"run/motion_persistence_{shard}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
