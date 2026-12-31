"""Transfer test. Four camera queries per scene. No target image enters the decoder."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import arc_data, locked, probes, shield, sightline, source
from . import view3d as v
from .program import Scene
from .return_eval import TINT, measure, questions
from .shield_data import CACHE, DIGESTS

OUT = Path("run/motion_shield.json")


def photo(i):
    with np.load(v.ROOT / "shield.npz") as f:
        data = dict(f)
    cams = [v.camera(data, i, j) for j in range(12)]
    _, r = v.frame([cams[j] for j in v.SOURCE])
    seq = str(data["ids"][i])
    points = probes.read(seq)
    idx, clicks = questions(points, cams[0], r, count=18)
    xy, seen, inside = [], [], []
    for j in v.TARGET:
        uv, ok = probes.projection(points, cams[j], r)
        _, z = cams[j].project(points)
        xy.append(uv[idx])
        seen.append(ok[idx])
        inside.append(((z > 0) & ((uv >= 1) & (uv < 127)).all(1))[idx])
    detail = {
        "category": str(data["classes"][i]),
        "frames": data["frame_indices"][i].tolist(),
        "video_hash": str(data["sha256"][i]),
    }
    return (
        seq,
        cams,
        data["rgb"][i],
        arc_data.read(data, i),
        clicks,
        np.array(xy),
        np.array(seen),
        np.array(inside),
        detail,
    )


def movi(shard, index):
    from itertools import islice

    from .occlusion_movi import prepare

    item = next(islice(source.scenes("test", shard, diagnostic=True), index, None))
    cams, rgb, arc, clicks, xy, seen, inside, detail = prepare(item, count=18)
    return (
        item["id"],
        cams,
        rgb,
        arc,
        clicks[:18],
        xy[:, :18],
        seen[:, :18],
        inside[:, :18],
        detail,
    )


def run(job):
    cv2.setNumThreads(1)
    group, i = job
    key = f"{group}_{i:02d}"
    dest = CACHE / (key + ".json")
    seq, cams, rgb, arc, clicks, xy, seen, inside, detail = (
        photo(i) if group == "photo" else movi(int(group), i)
    )
    src = [cams[j] for j in v.SOURCE]
    clouds, o, r = v.reconstruct(rgb[list(v.SOURCE)], src)
    scene = Scene(clouds["stereo"])
    records = sightline.compile_edits(scene.base, o, r, src, arc, clicks)
    ids = [scene.select(t["path"]) for t in records]
    rows = []
    views = []
    np.savez_compressed(
        CACHE / (key + ".npz"),
        cloud=scene.base,
        o=o,
        r=r,
        rgb=rgb,
        **{
            field: np.array([getattr(c, field) for c in cams])
            for field in v.Camera.__annotations__
        },
    )
    for t, j in enumerate(v.TARGET):
        target = cams[j]
        gains, trace = shield.gains(scene.base, o, r, src, target)
        valid = np.flatnonzero(inside[t])
        decisions = [
            shield.decide(scene.base, o, r, src, target, records[k]) for k in valid
        ]
        images = {}
        measurements = {}
        for m in shield.METHODS:
            selected = [ids[k] for k in valid] if m in ("base", "partial") else []
            base, edits = locked.draw(
                scene.base, o, r, src, target, selected, TINT, gain=gains[m]
            )
            images[m] = v.metrics(rgb[j], base)
            if selected:
                measurements[m] = [
                    measure(base, edit, xy[t, k])
                    for k, edit in zip(valid, edits, strict=True)
                ]
        views.append({"view": j, "metrics": images, "trace": trace})
        for h, k in enumerate(valid):
            rows.append(
                {
                    "query": int(k),
                    "view": j,
                    "visible": bool(seen[t, k]),
                    "target": xy[t, k].tolist(),
                    **decisions[h],
                    "gain": float(gains["partial"][ids[k]].mean()),
                    **{m: items[h] for m, items in measurements.items()},
                }
            )
    record = {
        "id": seq,
        "key": key,
        "domain": "photo" if group == "photo" else "movi",
        "detail": detail,
        "hash": hashlib.sha256(scene.base.tobytes()).hexdigest(),
        "views": views,
        "rows": rows,
        "commands": [
            {k: a[k] for k in ("click", "path", "direction")} for a in records
        ],
    }
    dest.write_text(json.dumps(record, allow_nan=False) + "\n")
    print(key, seq, len(rows), sum(a["visible"] for a in rows), flush=True)
    return key


def jobs():
    for i in range(24):
        yield ("photo", i)
    for shard, count in zip(DIGESTS, [15, 16], strict=True):
        assert source.get("test", shard) == DIGESTS[shard]
        for i in range(count):
            yield (str(shard), i)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--domain", choices=("photo", "movi", "both"), default="both")
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [
        (g, i)
        for g, i in jobs()
        if (args.domain == "both" or (args.domain == "photo") == (g == "photo"))
        and not (args.resume and (CACHE / f"{g}_{i:02d}.json").exists())
    ]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, todo))
