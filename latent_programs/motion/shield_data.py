"""Get four additional test views from each of 24 previously used uCO3D videos."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import arc_data, real, source
from . import view3d as v

DIGESTS = {
    6: "fce27e0daa3edc84b5888190fe975c7231674cdf1f426965af1f4ae45e7f677c",
    7: "db77158920306ad10a6a6c0bfa5fe05559a75f9e6b27ac331b45fed13e51cb9d",
}
CACHE = v.ROOT / "shield"


def refresh(row):
    seq = str(row["ids"])
    path = v.ROOT / (seq + ".mp4")
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == str(row["sha256"])
    meta = arc_data.samples(seq, *row["frame_numbers"][[0, -1]])
    target = np.array(v.TARGET)
    times = row["timestamps"]
    when = 0.5 * (times[target - 1] + times[target])
    idx = np.abs(meta["timestamps"][:, None] - when).argmin(0)
    rgb, actual, fps = real._decode(
        path, meta["timestamps"][idx], meta["source_hw"][idx]
    )
    assert row["fps"] == fps
    old = row["frame_indices"].copy()
    assert np.all((actual > old[target - 1]) & (actual < old[target]))
    for k, z in meta.items():
        # azimuth_deg depends on coordinate axes chosen for the entire sequence.
        if k != "azimuth_deg":
            row[k][target] = z[idx]
    row["rgb"][target] = rgb
    row["frame_indices"][target] = actual
    print(seq, actual.tolist(), flush=True)
    return row


def stage():
    CACHE.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    rows = []
    for split in ("real", "fresh", "unseen"):
        with np.load(v.ROOT / (split + ".npz")) as f:
            data = dict(f)
        for i in range(8):
            rows.append(
                {
                    k: x[i]
                    for k, x in data.items()
                    if k not in ("azimuth_deg", "span_deg")
                }
            )
    assert len({a["sha256"] for a in rows}) == len({a["ids"] for a in rows}) == 24
    with ThreadPoolExecutor(2) as pool:
        shots = list(pool.map(refresh, rows))
    np.savez_compressed(
        v.ROOT / "shield.npz", **{k: np.stack([a[k] for a in shots]) for k in shots[0]}
    )
    for shard, digest in DIGESTS.items():
        if source.get("test", shard) != digest:
            raise ValueError("unexpected MOVi-E digest")


if __name__ == "__main__":
    stage()
