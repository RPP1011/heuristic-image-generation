"""Independent MOVi-E confirmation of the source-only correction. No edit gates."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import resolve, source
from . import view3d as v
from .geometry import rotations
from .occlusion_movi import FRAMES
from .refine_test_views import summarize
from .refine_tracks import refine
from .shield_eval import CACHE, OUT

DIGEST = "6fa519eac223d3705d6bbbc664637afde4fbb1059e1b3804f283a06d39b4e439"
DEST = Path("run/motion_refine_confirm.json")


def run(job):
    index, item = job
    cv2.setNumThreads(1)
    key = f"8_{index:02d}"
    cams = [
        v.Camera(q * [-1, 1, -1], p, np.full(2, item["focal"]), np.full(2, 63.5), 0.0)
        for q, p in zip(rotations(item["quat"]), item["pose"], strict=True)
    ]
    src = [cams[FRAMES[j]] for j in v.SOURCE]
    images = item["rgb"][[FRAMES[j] for j in v.SOURCE]]
    clouds, o, r = v.reconstruct(images, src)
    cloud = clouds["stereo"]
    revised, control, trace = refine(cloud, o, r, src, images)
    assert np.array_equal(revised[:, 3:], cloud[:, 3:])
    frames = []
    examples = []
    for j in v.TARGET:
        row = {}
        target = cams[FRAMES[j]]
        ref = item["rgb"][FRAMES[j]]
        images = [ref]
        for m, c in (("base", cloud), ("tracks", revised), ("shuffle", control)):
            image, _ = resolve.render(c, o, r, src, target)
            row[m] = v.metrics(ref, image)
            images.append(image)
        examples.append(images)
        frames.append(row)
    np.savez_compressed(CACHE / (key + "_images.npz"), images=np.array(examples))
    print(key, item["id"], flush=True)
    return {
        "id": item["id"],
        "key": key,
        "hash": hashlib.sha256(revised.tobytes()).hexdigest(),
        "codes": len(revised),
        "trace": trace,
        "frames": frames,
    }


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    if source.get("test", 8) != DIGEST:
        raise ValueError("unexpected shard")
    prior = {
        a["id"] for a in json.loads(OUT.read_text())["scenes"] if a["domain"] == "movi"
    }
    inputs = [
        {k: item[k] for k in ("id", "rgb", "focal", "quat", "pose")}
        for item in source.scenes("test", 8)
    ]
    ids = {a["id"] for a in inputs}
    assert len(ids) == len(inputs) and not prior.intersection(ids)
    with ProcessPoolExecutor(3) as pool:
        scenes = list(pool.map(run, enumerate(inputs)))
    summary = summarize(scenes)
    DEST.write_text(
        json.dumps({"summary": summary, "scenes": scenes}, indent=1, allow_nan=False)
        + "\n"
    )
    print(summary)
