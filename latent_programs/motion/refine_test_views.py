"""Exploratory test on the completed shield study, with no additional input images."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import resolve
from . import view3d as v
from .refine_tracks import refine
from .shield_replay import CACHE, OUT, load
from .shield_report import paired

DEST = Path("run/motion_refine.json")


def run(record):
    cv2.setNumThreads(1)
    scene, o, r, cams = load(record)
    with np.load(CACHE / (record["key"] + ".npz")) as data:
        rgb = data["rgb"]
    src = [cams[j] for j in v.SOURCE]
    revised, control, trace = refine(scene.base, o, r, src, rgb[list(v.SOURCE)])
    assert np.array_equal(revised[:, 3:], scene.base[:, 3:])
    frames = []
    for j, view in zip(v.TARGET, record["views"], strict=True):
        row = {"base": view["metrics"]["base"]}
        for m, c in (("tracks", revised), ("shuffle", control)):
            image, _ = resolve.render(c, o, r, src, cams[j])
            if m == "tracks":
                np.save(CACHE / f"{record['key']}_tracks_{j}.npy", image)
            row[m] = v.metrics(rgb[j], image)
        frames.append(row)
    result = {
        "domain": record["domain"],
        "key": record["key"],
        "hash": hashlib.sha256(revised.tobytes()).hexdigest(),
        "codes": len(revised),
        "trace": trace,
        "frames": frames,
    }
    print(record["key"], sum(t["changed"][0] for t in trace), flush=True)
    return result


def summarize(rows):
    points = sum(a["codes"] for a in rows)
    changed = [sum(t["changed"][i] for a in rows for t in a["trace"]) for i in (0, 1)]
    summary = {"points": points, "changed": changed}
    for key in ("mae", "ssim", "center_mae"):
        scores = {
            m: np.array([np.mean([f[m][key] for f in a["frames"]]) for a in rows])
            for m in ("base", "tracks", "shuffle")
        }
        summary[key] = {m: float(u.mean()) for m, u in scores.items()}
        for m in ("base", "shuffle"):
            summary[key]["minus_" + m] = paired(scores["tracks"] - scores[m])
    return summary


if __name__ == "__main__":
    data = json.loads(OUT.read_text())
    with ProcessPoolExecutor(3) as pool:
        cases = list(pool.map(run, data["scenes"]))
    report = {
        d: summarize([c for c in cases if c["domain"] == d]) for d in ("photo", "movi")
    }
    print(report)
    DEST.write_text(
        json.dumps({"summary": report, "scenes": cases}, indent=1, allow_nan=False)
        + "\n"
    )
