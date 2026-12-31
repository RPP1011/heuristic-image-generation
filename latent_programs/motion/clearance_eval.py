"""Fixed visibility comparisons on new photo views and MOVi-E test shard 8."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import (
    clearance,
    interval_data,
    locked,
    occlusion_movi,
    probes,
    sightline,
    source,
)
from . import view3d as v
from .clearance_data import CACHE
from .interval_eval import OUT as INTERVAL
from .interval_eval import ROOT
from .program import Scene
from .refine_confirm import DIGEST
from .refine_tracks import refine
from .return_eval import TINT, measure, questions

OUT = Path("run/motion_clearance.json")


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def photo(record):
    key = record["key"]
    split, i = key.rsplit("_", 1)
    with np.load(CACHE / (key + "_views.npz")) as f:
        d = {k: a[None] for k, a in f.items()}
    cams = [v.camera(d, 0, j) for j in range(12)]
    seq = str(d["ids"][0])
    assert seq == record["id"] and str(d["sha256"][0]) == record["video_hash"]
    with np.load(ROOT / (key + ".npz")) as f:
        o, r = f["o"], float(f["r"])
        old, new = f["base"], f["confidence"]
    for m, c in (("base", old), ("confidence", new)):
        assert digest(c) == record["methods"][m]["hash"]
    intervals = interval_data.read(split, int(i))
    indices = d["frame_indices"][0]
    for k, (_, _, ids) in enumerate(intervals):
        np.testing.assert_array_equal(ids, record["intervals"][k])
        np.testing.assert_array_equal(
            ids[[0, -1]], indices[list(v.SOURCE[2 * k : 2 * k + 2])]
        )
        assert ids[-1] < indices[v.TARGET[k]] and (
            k == 3 or indices[v.TARGET[k]] < intervals[k + 1][2][0]
        )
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
        "frames": indices.tolist(),
        "preceding": d["left"][0].tolist(),
        "following": d["right"][0].tolist(),
        "category": record["category"],
    }
    return (
        seq,
        old,
        new,
        o,
        r,
        cams,
        d["rgb"][0],
        (None, *intervals[0]),
        clicks,
        np.array(xy),
        np.array(seen),
        np.array(inside),
        detail,
    )


def movi(item):
    cams, rgb, arc, clicks, xy, seen, inside, detail = occlusion_movi.prepare(
        item, count=18
    )
    src = [cams[j] for j in v.SOURCE]
    images = rgb[list(v.SOURCE)]
    clouds, o, r = v.reconstruct(images, src)
    old = clouds["stereo"]
    new, _, _ = refine(old, o, r, src, images)
    return item["id"], old, new, o, r, cams, rgb, arc, clicks, xy, seen, inside, detail


def evaluate(job):
    cv2.setNumThreads(1)
    key, item = job
    sim = key.startswith("movi")
    seq, old, new, o, r, cams, rgb, arc, clicks, xy, seen, inside, detail = (
        movi(item) if sim else photo(item)
    )
    src = [cams[j] for j in v.SOURCE]
    records = sightline.compile_edits(old, o, r, src, arc, clicks)
    cmds = [{k: t[k] for k in ("path", "direction", "click")} for t in records]
    if not sim:
        for a, b in zip(cmds[:10], item["commands"], strict=True):
            assert (a["path"], a["direction"]) == (b["path"], b["direction"])
    base = Scene(old)
    nearest = [base.select(t["path"]) for t in cmds]
    ids = [clearance.select(new, o, r, src, t) for t in cmds]
    for t, chosen in zip(cmds, ids, strict=True):
        t["ids"] = chosen.tolist()
    rows = []
    views = []
    for h, j in enumerate(v.TARGET):
        target = cams[j]
        before, old_edits = locked.draw(old, o, r, src, target, nearest, TINT)
        after, new_edits = locked.draw(new, o, r, src, target, ids, TINT)
        views.append(
            {
                "view": j,
                "base": v.metrics(rgb[j], before),
                "tracked": v.metrics(rgb[j], after),
            }
        )
        for k, t in enumerate(cmds):
            if not inside[h, k]:
                continue
            trace = clearance.decide(new, o, r, src, target, t["path"], t["direction"])
            baseline = clearance.decide(
                old, o, r, src, target, t["path"], t["direction"]
            )
            rows.append(
                {
                    "view": j,
                    "query": k,
                    "target": xy[h, k].tolist(),
                    "visible": bool(seen[h, k]),
                    "old": measure(before, old_edits[k], xy[h, k]),
                    "new": measure(after, new_edits[k], xy[h, k]),
                    "original_scores": baseline["scores"],
                    **trace,
                }
            )
    model = {
        k: np.stack([getattr(c, k) for c in cams])
        for k in ("rotation", "center", "principal", "focal", "k1")
    }
    np.savez_compressed(
        CACHE / (key + "_model.npz"), cloud=new, old=old, o=o, r=r, **model
    )
    result = {
        "key": key,
        "id": seq,
        "domain": "movi" if sim else "photo",
        "codes": len(new),
        "base_hash": digest(old),
        "hash": digest(new),
        "detail": detail,
        "commands": cmds,
        "views": views,
        "rows": rows,
    }
    (CACHE / (key + ".json")).write_text(json.dumps(result, allow_nan=False) + "\n")
    print(key, len(cmds), len(rows), flush=True)


def jobs(domain):
    if domain == "photo":
        data = json.loads(INTERVAL.read_text())["scenes"]
        with np.load(v.ROOT / "return.npz") as f:
            assert not set(f["sha256"]) & {x["video_hash"] for x in data}
        for x in data:
            yield x["key"], x
    else:
        assert source.get("test", 8) == DIGEST
        for i, item in enumerate(source.scenes("test", 8, diagnostic=True)):
            yield f"movi_{i:02d}", item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("photo", "movi"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        list(
            pool.map(
                evaluate,
                (
                    p
                    for p in jobs(args.domain)
                    if not (args.resume and (CACHE / (p[0] + ".json")).exists())
                ),
            )
        )
