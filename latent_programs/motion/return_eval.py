"""Test fixed membership and view-dependent tint visibility on new subjects."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import arc_data, blockers, locked, probes
from . import sightline as sl
from . import view3d as v
from .anchor_eval import TINT
from .program import Scene
from .transfer import footprint

CACHE = v.ROOT / "return"
OUT = Path("run/motion_return.json")
CUT = {
    "always": 0.0,
    "source": -0.26,
    "radial": -0.60,
    "simple": -0.23,
    "facing": 0.0,
    "joint": -0.03,
    "buffer": 0.0,
    "depth": -0.35,
    "simple_depth": -0.14,
    "combined": 0.04,
}


def questions(points, cam, r, count=36):
    """Sample broadly in the source image, never filtering on future views."""
    uv, ok = probes.projection(points, cam, r)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return [], np.empty((0, 2))
    xy = uv[idx]
    chosen = [idx[np.linalg.norm(xy - np.median(xy, 0), axis=1).argmin()]]
    dist = np.full(len(idx), np.inf)
    for _ in range(count - 1):
        dist = np.minimum(dist, np.linalg.norm(xy - uv[chosen[-1]], axis=1))
        if dist.max() < 3:
            break
        chosen.append(idx[dist.argmax()])
    return chosen, uv[chosen]


def scores(cloud, o, r, cams, target, record):
    path = record["path"]
    visible, trace = sl.decision(cloud, o, r, cams, target, path, record["direction"])
    ray = sl.unit((target.center - o) / r - record["radial"])
    values = {
        k: float(sl.unpack(code) @ ray) for k, code in record["directions"].items()
    }
    values.update(
        always=1.0,
        depth=2 * trace["clear"] - 1,
        buffer=2 * blockers.buffer(cloud, o, r, target, path) - 1,
        combined=trace["score"],
    )
    values["simple_depth"] = values["simple"] + 0.30 * values["depth"]
    assert visible == (values["combined"] >= CUT["combined"])
    return values, trace["depth"]


def measure(base, edit, xy):
    change = np.abs(base.astype(int) - edit).sum(2)
    patch = np.linalg.norm(v.PIXELS - xy, axis=2) <= 8
    center = footprint(base, edit, xy)
    return {
        "peak": int(change.max()),
        "local": int(change[patch].max(initial=0)),
        "error": center["error"],
        "fraction": center["fraction"],
    }


def subject(job):
    split, i = job
    cv2.setNumThreads(1)
    with np.load(v.ROOT / (split + ".npz")) as f:
        data = dict(f)
    cams = [v.camera(data, i, j) for j in v.SOURCE]
    seq = str(data["ids"][i])
    clouds, o, r = v.reconstruct(data["rgb"][i, list(v.SOURCE)], cams)
    scene = Scene(clouds["stereo"])
    arc = arc_data.read(data, i)
    pts = probes.read(seq)
    selected, clicks = questions(pts, cams[0], r)
    records = sl.compile_edits(scene.base, o, r, cams, arc, clicks)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(CACHE / (seq + ".npz"), cloud=scene.base, origin=o, radius=r)
    ids = [scene.select(t["path"]) for t in records]
    rows = []
    for j in v.TARGET:
        target = v.camera(data, i, j)
        # Identical base image and selection for all rules. Each gate either
        # emits this exact edited image or restores the unedited image.
        base, edits = locked.draw(scene.base, o, r, cams, target, ids, TINT)
        choices = [scores(scene.base, o, r, cams, target, t) for t in records]
        xy, seen = probes.projection(pts, target, r)
        _, z = target.project(pts)
        inside = (z > 0) & ((xy >= 1) & (xy < 127)).all(1)
        for k, p in enumerate(selected):
            if not inside[p]:
                continue
            near = inside & (np.abs(np.rint(xy) - np.rint(xy[p])) <= 1).all(1)
            strong = int(np.sum(near & (z < z[p] - 0.03 * r)))
            vals, detail = choices[k]
            rows.append(
                {
                    "query": k,
                    "view": j,
                    "target": xy[p].tolist(),
                    "visible": bool(seen[p]),
                    "blockers": strong,
                    "scores": vals,
                    "obstruction": detail,
                    **measure(base, edits[k], xy[p]),
                }
            )
    print(i, seq, len(records), len(rows), sum(x["visible"] for x in rows), flush=True)
    return {
        "id": seq,
        "class": str(data["classes"][i]),
        "hash": str(data["sha256"][i]),
        "cloud_sha256": hashlib.sha256(scene.base.tobytes()).hexdigest(),
        "records": records,
        "rows": rows,
    }


def episodes(rows):
    """First in-frame hidden to visible consecutive transition per address."""
    lookup = {(a["query"], a["view"]): n for n, a in enumerate(rows)}
    pairs = []
    for k in sorted({a["query"] for a in rows}):
        for j in range(1, len(v.TARGET)):
            a = lookup.get((k, v.TARGET[j - 1]))
            b = lookup.get((k, v.TARGET[j]))
            if (
                a is not None
                and b is not None
                and not rows[a]["visible"]
                and rows[b]["visible"]
            ):
                pairs.append((a, b))
                break
    return pairs


def metrics(rows, method):
    y = np.array([a["visible"] for a in rows], bool)
    if not y.any() or y.all():
        return {}
    z = np.array([a["scores"][method] for a in rows])
    delta = z[y, None] - z[None, ~y]
    show = z >= CUT[method]
    strict = np.array([a["blockers"] >= 3 for a in rows]) & ~y
    peak = np.array([a["peak"] for a in rows]) * show
    local = np.array([a["local"] for a in rows]) * show
    pairs = episodes(rows)
    hit = (local[y] >= 8).mean()
    quiet = (peak[~y] < 8).mean()
    d = {
        "auc": float((delta > 0).mean() + 0.5 * (delta == 0).mean()),
        "recall": float(show[y].mean()),
        "reject": float((~show[~y]).mean()),
        "balanced": float((hit + quiet) / 2),
        "hit": float(hit),
        "quiet": float(quiet),
        "strong": float((local[y] >= 32).mean()),
        "hidden_strong": float((peak[~y] >= 32).mean()),
    }
    if strict.any():
        d["strict_quiet"] = float((peak[strict] < 8).mean())
    if pairs:
        d["return"] = float(np.mean([peak[a] < 8 and local[b] >= 8 for a, b in pairs]))
        d["return_gate"] = float(np.mean([not show[a] and show[b] for a, b in pairs]))
    return d


def report(scenes):
    for rec in scenes:
        rec["episodes"] = episodes(rec["rows"])
        rec["metrics"] = {m: metrics(rec["rows"], m) for m in CUT}
    keys = sorted({k for s in scenes for k in s["metrics"]["combined"]})
    means = {}
    comparisons = {}
    for m in CUT:
        means[m] = {}
        comparisons[m] = {}
        for k in keys:
            cases = [s["metrics"] for s in scenes if k in s["metrics"][m]]
            values = np.array([s[m][k] for s in cases])
            means[m][k] = float(values.mean())
            delta = np.array([s["combined"][k] for s in cases]) - values
            samples = (
                np.random.default_rng(412).choice(delta, (10000, len(delta))).mean(1)
            )
            comparisons[m][k] = {
                "n": len(cases),
                "difference": float(delta.mean()),
                "wins": int((delta > 0).sum()),
                "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
    return {"cuts": CUT, "means": means, "combined_minus": comparisons}


def main(confirm):
    split = "return" if confirm else "orbit"
    with ProcessPoolExecutor(3) as pool:
        scenes = list(
            pool.map(subject, [(split, i) for i in range(8 if confirm else 12)])
        )
    summary = report(scenes)
    dest = OUT if confirm else CACHE / "development.json"
    dest.write_text(
        json.dumps({"summary": summary, "scenes": scenes}, indent=1, allow_nan=False)
        + "\n"
    )
    print(summary["means"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm", action="store_true")
    main(p.parse_args().confirm)
