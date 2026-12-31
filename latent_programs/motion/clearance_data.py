"""Stage new uCO3D query times between two prior held-out frames."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import arc_data, real
from . import view3d as v
from .interval_eval import ROOT

CACHE = v.ROOT / "clearance"


def stage(key):
    split, ix = key.rsplit("_", 1)
    i = int(ix)
    with np.load(v.ROOT / (split + ".npz")) as f:
        d = {
            k: a[i].copy() for k, a in f.items() if k not in ("azimuth_deg", "span_deg")
        }
    seq = str(d["ids"])
    path = v.ROOT / (seq + ".mp4")
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == str(d["sha256"])
    target = list(v.TARGET)
    earlier = "interval_holdout" if split == "orbit" else "shield"
    with np.load(v.ROOT / (earlier + ".npz")) as f:
        (p,) = np.flatnonzero(f["ids"] == seq)
        left = f["frame_indices"][p, target]
        time = f["timestamps"][p, target]
        np.testing.assert_array_equal(
            f["frame_indices"][p, list(v.SOURCE)], d["frame_indices"][list(v.SOURCE)]
        )
    meta = arc_data.samples(seq, *d["frame_numbers"][[0, -1]])
    when = 0.5 * (time + d["timestamps"][target])
    idx = np.abs(meta["timestamps"][:, None] - when).argmin(0)
    images, actual, fps = real._decode(
        path, meta["timestamps"][idx], meta["source_hw"][idx]
    )
    right = d["frame_indices"][target].copy()
    assert d["fps"] == fps and np.all((actual > left) & (actual < right))
    for k, z in meta.items():
        if k != "azimuth_deg":
            d[k][target] = z[idx]
    d["rgb"][target] = images
    d["frame_indices"][target] = actual
    with np.load(ROOT / (key + ".npz")) as f:
        assert len(f["confidence"]) == v.MAX_POINTS
    np.savez_compressed(CACHE / (key + "_views.npz"), left=left, right=right, **d)
    print(key, actual.tolist(), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    keys = [
        f"{s}_{i:02d}"
        for s in ("real", "fresh", "unseen", "orbit")
        for i in range(12 if s == "orbit" else 8)
    ]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(stage, keys))
