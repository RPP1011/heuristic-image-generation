"""Conditional confirmation on one previously unused MOVi-E test shard."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import source
from . import view3d as v
from .crossing_eval import CACHE, OUT, digest, evaluate
from .crossing_report import passed, write
from .geometry import rotations
from .occlusion_movi import FRAMES
from .shield_eval import CACHE as OBSERVED

SHARD = 9
DEST = OUT.with_name("motion_crossing_confirm.json")


def run(job):
    cv2.setNumThreads(1)
    i, item = job
    key = f"{SHARD}_{i:02d}"
    cams = [
        v.Camera(q * [-1, 1, -1], p, np.full(2, item["focal"]), np.full(2, 63.5), 0.0)
        for q, p in zip(rotations(item["quat"]), item["pose"], strict=True)
    ]
    cams = [cams[j] for j in FRAMES]
    rgb = item["rgb"][list(FRAMES)]
    seg = item["seg"][list(FRAMES)]
    clouds, o, r = v.reconstruct(rgb[list(v.SOURCE)], [cams[j] for j in v.SOURCE])
    cloud = clouds["stereo"]
    np.savez_compressed(
        OBSERVED / (key + ".npz"),
        cloud=cloud,
        o=o,
        r=r,
        rgb=rgb,
        **{
            k: np.stack([getattr(c, k) for c in cams]) for k in v.Camera.__annotations__
        },
    )
    # Same evaluation function with the click experiment disabled.
    rec = {
        "id": item["id"],
        "key": key,
        "hash": digest(cloud),
        "commands": [],
        "rows": [],
        "detail": {"dynamic_mask": [], "nearer_mask": []},
    }
    evaluate((rec, rgb, seg, item["dynamic"]))
    return json.loads((CACHE / (key + ".json")).read_text())


if __name__ == "__main__":
    prior = json.loads(OUT.read_text())
    if not passed(prior["summary"]):
        raise SystemExit("Image criteria failed. No new data.")
    actual = source.get("test", SHARD)
    check = OUT.with_name("motion_crossing_shard.sha256")
    if check.exists() and actual != check.read_text().split()[0]:
        raise ValueError("unexpected test shard")
    check.write_text(
        actual + "  " + str(source.ROOT / source.name("test", SHARD)) + "\n"
    )
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    OBSERVED.mkdir(exist_ok=True, parents=True)
    samples = [
        {k: item[k] for k in ("id", "rgb", "seg", "dynamic", "pose", "quat", "focal")}
        for item in source.scenes("test", SHARD)
    ]
    earlier = {x["id"] for x in prior["scenes"]}
    earlier.update(
        x["id"]
        for x in json.loads(OUT.with_name("motion_refine_confirm.json").read_text())[
            "scenes"
        ]
    )
    ids = {x["id"] for x in samples}
    assert 1 <= len(samples) == len(ids) <= 16 and not earlier.intersection(ids)
    print(actual, len(ids), flush=True)
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(run, enumerate(samples)))
    write(records, DEST, edit=False)
