"""Choose new orbit query cameras independently of tracking and image content."""

import cv2
import numpy as np

from . import shield_data
from . import view3d as v


def stage():
    cv2.setNumThreads(1)
    with np.load(v.ROOT / "orbit.npz") as f:
        base = {k: f[k] for k in f.files if k not in ("span_deg", "azimuth_deg")}
    rgb = base["rgb"][:, v.SOURCE].copy()
    assert len(base["ids"]) == 12
    used = set()
    for split in ("shield", "return"):
        with np.load(v.ROOT / (split + ".npz")) as f:
            used.update(f["sha256"].tolist())
    assert len(used) == 32 and not used.intersection(base["sha256"])
    rows = [shield_data.refresh({k: a[i] for k, a in base.items()}) for i in range(12)]
    result = {k: np.stack([item[k] for item in rows]) for k in rows[0]}
    np.testing.assert_array_equal(rgb, result["rgb"][:, v.SOURCE])
    np.savez_compressed(v.ROOT / "interval_holdout.npz", **result)


if __name__ == "__main__":
    stage()
