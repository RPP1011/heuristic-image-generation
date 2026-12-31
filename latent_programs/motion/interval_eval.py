"""Evaluate dense source arcs on real photo codes at a fixed byte budget."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import (
    interval,
    interval_confidence,
    interval_data,
    locked,
    probes,
    resolve,
    sightline,
)
from . import view3d as v
from .interval_select import select
from .program import Scene
from .return_eval import TINT, measure, questions

ROOT = v.ROOT / "interval_views"
OUT = Path("run/motion_interval.json")
METHODS = ("base", "stride", "dense", "shuffle", "confidence")
EDIT = ("base", "dense", "compact")


def dataset(split, i):
    if split in ("real", "fresh", "unseen"):
        name = "shield"
        index = 8 * ("real", "fresh", "unseen").index(split) + i
    else:
        name = "interval_holdout" if split == "orbit" else split
        index = i
    with np.load(v.ROOT / (name + ".npz")) as z:
        d = {k: z[k][index : index + 1] for k in z.files}
    return (
        str(d["ids"][0]),
        [v.camera(d, 0, j) for j in range(12)],
        d["rgb"][0],
        d["frame_indices"][0],
        str(d["sha256"][0]),
        str(d["classes"][0]),
    )


def encode(images, cams, arcs):
    clouds, o, r = v.reconstruct(images, cams)
    c = clouds["stereo"]
    obs = interval.track(c, o, r, cams, images, arcs)
    dense, shuffle, q, shifts, trace = interval.place(c, o, r, cams, obs)
    sparse = interval.track(c, o, r, cams, images, arcs, stride=3)
    stride, _, _, _, _ = interval.place(c, o, r, cams, sparse)
    confidence, weights = interval_confidence.confidence(dense, o, r, cams, q, shifts)
    result = {
        "base": c,
        "stride": stride,
        "dense": dense,
        "shuffle": shuffle,
        "confidence": confidence,
    }
    for a in result.values():
        assert np.array_equal(a[:, 3:5], c[:, 3:5]) and np.array_equal(
            a[:, 5] >> 5, c[:, 5] >> 5
        )
    return result, o, r, obs, {"sources": trace, "weights": weights}


def geometry(clouds, o, r, cams, obs, points):
    """Reference depth near originating pixels. Never used for calibration."""
    ids = []
    xyz = []
    for k, cam in enumerate(cams):
        uv, vis = probes.projection(points, cam, r)
        if not np.any(vis):
            continue
        sel = np.flatnonzero(clouds["base"][:, 5] >> 5 == k)
        dist, index = cKDTree(uv[vis]).query(obs[sel, :2])
        ids.append(sel[dist <= 1])
        xyz.append(points[vis][index[dist <= 1]])
    idx = np.concatenate(ids)
    truth = np.concatenate(xyz)
    out = {"matched": len(idx)}
    if not len(idx):
        return out
    for m in ("base", "dense", "stride", "shuffle"):
        estimate = o + (clouds[m][idx, :3].astype(float) - 127.5) * (r / 128)
        err = np.linalg.norm(estimate - truth, axis=1) / r
        out[m] = {"distance": float(err.mean()), "within": float((err <= 0.03).mean())}
    return out


def compile_commands(clouds, o, r, src, arcs, clicks):
    gray, cams, ids = arcs[0]
    rows = sightline.compile_edits(
        clouds["base"], o, r, src, (None, gray, cams, ids), clicks
    )
    commands = []
    inputs = {m: [] for m in EDIT}
    old = Scene(clouds["base"])
    dense = Scene(clouds["dense"])
    for row in rows:
        path, direction = row["path"], row["direction"]
        inputs["base"].append(old.select(path))
        inputs["dense"].append(dense.select(path))
        indices, trace = select(dense.base, o, r, src, path, direction)
        inputs["compact"].append(indices)
        commands.append(
            {
                "path": path,
                "direction": direction,
                "click": row["click"],
                "tracking": row["tracking"],
                "selection": trace,
            }
        )
    return commands, inputs


def evaluate(job):
    cv2.setNumThreads(1)
    split, i = job
    key = f"{split}_{i:02d}"
    seq, cams, rgb, ids, digest, name = dataset(split, i)
    src = [cams[j] for j in v.SOURCE]
    arcs = interval_data.read(split, i)
    frames = [a[2].tolist() for a in arcs]
    held = ids[list(v.TARGET)]
    for t, pair in enumerate(frames):
        assert [pair[0], pair[-1]] == ids[list(v.SOURCE[2 * t : 2 * t + 2])].tolist()
        assert pair[-1] < held[t] and (t == 3 or held[t] < frames[t + 1][0])
    clouds, o, r, obs, trace = encode(rgb[list(v.SOURCE)], src, arcs)
    np.savez_compressed(ROOT / (key + ".npz"), o=o, r=r, **clouds)
    points = probes.read(seq)
    geometry_scores = geometry(clouds, o, r, src, obs, points)
    idx, clicks = questions(points, src[0], r, count=10)
    commands, inputs = compile_commands(clouds, o, r, src, arcs, clicks)
    views = []
    rows = []
    for j in v.TARGET:
        target = cams[j]
        xy, vis = probes.projection(points, target, r)
        visible = np.flatnonzero(vis[idx])
        scores = {}
        edits = {}
        for m in METHODS:
            if m in ("base", "dense"):
                variants = [m] if m == "base" else ["dense", "compact"]
                selections = [inputs[rule][k] for rule in variants for k in visible]
                base, changed = locked.draw(
                    clouds[m], o, r, src, target, selections, TINT
                )
                for l, rule in enumerate(variants):
                    for h, k in enumerate(visible):
                        edits[rule, int(k)] = measure(
                            base, changed[l * len(visible) + h], xy[idx[k]]
                        )
            else:
                base, _ = resolve.render(clouds[m], o, r, src, target)
            scores[m] = v.metrics(rgb[j], base)
        views.append({"view": j, "metrics": scores})
        for k in visible:
            rows.append(
                {
                    "view": j,
                    "query": int(k),
                    "target": xy[idx[k]].tolist(),
                    **{m: edits[m, int(k)] for m in EDIT},
                }
            )
    code = {
        m: {
            "changed": int(np.sum((a[:, :3] != clouds["base"][:, :3]).any(1))),
            "hash": hashlib.sha256(a.tobytes()).hexdigest(),
        }
        for m, a in clouds.items()
    }
    rec = {
        "id": seq,
        "key": key,
        "category": name,
        "video_hash": digest,
        "queries": held.tolist(),
        "intervals": frames,
        "codes": len(obs),
        "methods": code,
        "trace": trace,
        "geometry": geometry_scores,
        "views": views,
        "commands": commands,
        "visible": rows,
    }
    (ROOT / (key + ".json")).write_text(json.dumps(rec, allow_nan=False) + "\n")
    print(key, len(obs), code["dense"]["changed"], len(rows), flush=True)
    return key


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=interval_data.SPLITS, nargs="+")
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    jobs = [
        (s, i)
        for s in args.split
        for i in range(12 if s == "orbit" else 8)
        if not (args.resume and (ROOT / f"{s}_{i:02d}.json").exists())
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(evaluate, jobs))
