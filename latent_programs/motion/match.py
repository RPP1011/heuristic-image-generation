"""Fixed RGB correspondence controls. No fitting and no future input."""

import json
from pathlib import Path

import cv2
import numpy as np

from .forecast import norm, options
from .pilot import TIMES, interval, masks
from .source import get, scenes


def displacement(previous, present):
    # Current pixel at (4x+2,4y+2) is also the evaluation sample.
    earlier, current = [
        cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in (previous, present)
    ]
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    estimator.setFinestScale(0)
    return -estimator.calc(current, earlier, None)


def match(frames):
    _, _, obs = options(frames)
    dense = displacement(*frames[1:])
    return {
        "fixed": obs["forecast"],
        "lk_velocity": obs["flow"],
        "dis": dense[2::4, 2::4],
        "dis_cell": dense.reshape(32, 4, 32, 4, 2).mean((1, 3)),
    }


def evaluate(scene):
    stats = {}
    for t in TIMES:
        pred = match(scene["rgb"][t - 2 : t + 1])
        y, _, regions = masks(scene, t)
        err = norm(np.stack(list(pred.values()), axis=2) - y[:, :, None])
        for k, m in regions.items():
            stats.setdefault(k, []).append(err[m])
    out = {"id": scene["id"]}
    for k, items in stats.items():
        x = np.concatenate(items)
        if len(x):
            out[k] = {
                "points": len(x),
                **dict(zip(pred, x.astype(float).mean(0).tolist())),
            }
    return out


def main():
    cv2.setNumThreads(1)
    report = {}
    for stage, shards in (("development", [0, 1]), ("fresh", [2])):
        sha = [get("test", i) for i in shards]
        rows = [evaluate(s) for i in shards for s in scenes("test", i)]
        summary = {}
        for k in ("dynamic", "hidden", "static", "visible"):
            group = [r[k] for r in rows if k in r]
            mean = {
                method: float(np.mean([r[method] for r in group]))
                for method in group[0]
                if method != "points"
            }
            summary[k] = {
                "mean": mean,
                "points": sum(r["points"] for r in group),
                "clips": len(group),
                "gain_ci": interval([r["fixed"] - r["dis"] for r in group]),
            }
        report[stage] = {"sha256": sha, "per_clip": rows, "summary": summary}
        print(stage, summary, flush=True)
    Path("run/motion_match.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
