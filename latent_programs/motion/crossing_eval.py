"""Evaluate time and motion separately in one shared quantized renderer."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import (
    appearance,
    crossing,
    crossing_gate,
    crossing_groups,
    crossing_plane,
    locked,
    source,
)
from . import view3d as v
from .occlusion_movi import FRAMES
from .program import Scene
from .refine_tracks import refine
from .return_eval import TINT, measure
from .shield_data import DIGESTS
from .shield_replay import OUT as SHIELD
from .shield_replay import load

CACHE = v.ROOT / "crossing"
OUT = Path("run/motion_crossing.json")
METHODS = (
    "static",
    "time",
    "shuffle",
    "reverse",
    "full",
    "motion",
    "rgb_time",
    "rgb_motion",
)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def measurements(ref, render, mask):
    d = v.metrics(ref, render)
    if mask.any():
        d["dynamic"] = float(np.abs(ref[mask].astype(float) - render[mask]).mean())
    return d


def group_scores(
    group, cloud, moved, o, r, src, target, source_labels, labels, dynamic
):
    """Instance and mask checks on a preselected group. No labels for discovery."""

    def instance(c, cam, seg):
        xy, z = crossing.project(c, o, r, cam)
        keep = (z > 0) & ((xy >= 0) & (xy < 128)).all(1)
        x, y = np.rint(xy).astype(int).clip(0, 127).T
        return np.where(keep, seg[y, x].astype(int), -1)

    initial = instance(cloud, src, source_labels)
    fixed = instance(cloud, target, labels)
    final = instance(moved, target, labels)
    label = int(initial[group["seed"]])

    def fraction(a, b):
        return float(np.mean((a[b] == label) & (label > 0)))

    ids = group["ids"]
    other = group["nearest"]
    result = {
        "seed": group["seed"],
        "velocity": group["velocity"],
        "center": group["center"],
        "count": len(ids),
        "instance": label,
        "dynamic": bool(label > 0 and dynamic[label]),
        "hash": digest(ids.astype("<i4")),
        "initial": fraction(initial, ids),
        "near_initial": fraction(initial, other),
        "fixed": fraction(fixed, ids),
        "motion": fraction(final, ids),
        "near_motion": fraction(final, other),
    }
    return result


def evaluate(job):
    cv2.setNumThreads(1)
    rec, rgb, seg, dynamic = job
    key = rec["key"]
    scene, o, r, cams = load(rec)
    src = [cams[j] for j in v.SOURCE]
    images = rgb[list(v.SOURCE)]
    cloud, _, _ = refine(scene.base, o, r, src, images)
    full = crossing.measure(images, src, o, r, cloud)
    code = crossing.pack(full)
    speed = crossing.unpack(code)
    flat, origin, radius, plane = crossing_plane.encode(images, len(cloud))
    raw = crossing.unpack(
        crossing.pack(crossing.measure(images, plane, origin, radius, flat))
    )
    cmds = rec["commands"]
    codes = [
        appearance.observe(images, src, o, r, c["path"], c["click"])["search"]
        for c in cmds
    ]
    program = Scene(cloud)
    edits = [program.select(t["path"]) for t in cmds]
    views = []
    rows = []
    for j in v.TARGET:
        target = cams[j]
        time = FRAMES[j]
        metrics = {}
        for name in METHODS:
            image_only = name.startswith("rgb_")
            model, center, scale, source_cams, dest, field = (
                (flat, origin, radius, plane, plane[0], raw)
                if image_only
                else (cloud, o, r, src, target, full if name == "full" else speed)
            )
            rule = "motion" if name == "full" else name.removeprefix("rgb_")
            c, g = crossing.move(
                model, field, source_cams, center, scale, time, mode=rule
            )
            base, variants = locked.draw(
                c,
                center,
                scale,
                source_cams,
                dest,
                edits if name == "motion" else [],
                TINT,
                gain=g,
            )
            metrics[name] = measurements(rgb[j], base, dynamic[seg[j]])
            if name == "motion":
                moved = c
                trace = crossing_gate.evidence(
                    cloud, c, speed, g, o, r, target, time, cmds, codes
                )
                for row in rec["rows"]:
                    if row["view"] != j:
                        continue
                    k = row["query"]
                    rows.append(
                        {
                            "view": j,
                            "query": k,
                            "visible": row["visible"],
                            "target": row["target"],
                            **trace[k],
                            **measure(base, variants[k], np.asarray(row["target"])),
                        }
                    )
        left = int(np.searchsorted(crossing.TIMES, time) - 1)
        group = crossing_groups.propose(cloud, speed, o, r, src[left], left)
        detail = None
        if group is not None:
            detail = group_scores(
                group,
                cloud,
                moved,
                o,
                r,
                src[left],
                target,
                seg[v.SOURCE[left]],
                seg[j],
                dynamic,
            )
        changed = int(np.any(moved[:, :3] != cloud[:, :3], axis=1).sum())
        views.append(
            {
                "view": j,
                "time": time,
                "metrics": metrics,
                "group": detail,
                "changed": changed,
            }
        )
    np.savez_compressed(CACHE / (key + ".npz"), cloud=cloud, code=code)
    result = {
        "key": key,
        "id": rec["id"],
        "points": len(cloud),
        "hash": digest(cloud),
        "motion_hash": digest(code),
        "zero": int((code == 119).sum()),
        "codes": codes,
        "rows": rows,
        "views": views,
        "detail": {k: rec["detail"][k] for k in ("dynamic_mask", "nearer_mask")},
    }
    (CACHE / (key + ".json")).write_text(json.dumps(result, allow_nan=False) + "\n")
    print(key, len(cloud), len(rows), flush=True)


def jobs():
    inputs = {
        a["key"]: a
        for a in json.loads(SHIELD.read_text())["scenes"]
        if a["domain"] == "movi"
    }
    for shard, expected in DIGESTS.items():
        if source.get("test", shard) != expected:
            raise ValueError("different movie archive")
        for i, item in enumerate(source.scenes("test", shard)):
            key = f"{shard}_{i:02d}"
            rec = inputs[key]
            assert rec["id"] == item["id"]
            yield (
                rec,
                item["rgb"][list(FRAMES)],
                item["seg"][list(FRAMES)],
                item["dynamic"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                evaluate,
                (
                    job
                    for job in jobs()
                    if not (
                        args.resume and (CACHE / (job[0]["key"] + ".json")).exists()
                    )
                ),
            )
        )
