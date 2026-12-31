"""Bind a motion group once, then control speed and tint independently of its IDs."""

import numpy as np

from . import crossing, crossing_groups, locked
from . import view3d as v
from .crossing_eval import CACHE, digest
from .shield_eval import CACHE as OBSERVED


def load(rec):
    key = rec["key"]
    with np.load(CACHE / (key + ".npz")) as f:
        cloud, code = f["cloud"], f["code"]
    if digest(cloud) != rec["hash"] or digest(code) != rec["motion_hash"]:
        raise ValueError("scene or motion bytes changed")
    with np.load(OBSERVED / (key + ".npz")) as data:
        o, r = data["o"], float(data["r"])
        fields = {k: data[k] for k in v.Camera.__annotations__}
    cams = [
        v.Camera(**{k: float(a[i]) if k == "k1" else a[i] for k, a in fields.items()})
        for i in range(12)
    ]
    return Program(cloud, code, o, r, [cams[j] for j in v.SOURCE]), cams


class Program:
    def __init__(self, cloud, code, o, r, src):
        if len(src) != 8 or cloud.dtype != np.uint8 or cloud.shape != (len(code), 6):
            raise ValueError("need one byte per scene point and eight cameras")
        self.cloud = cloud.copy()
        self.code = code.copy()
        self.speed = crossing.unpack(code)
        self.o, self.r, self.src = o, r, src

    def bind(self, index):
        if not 0 <= index < 8:
            raise ValueError("invalid source index")
        return crossing_groups.propose(
            self.cloud, self.speed, self.o, self.r, self.src[index], index
        )

    def draw(
        self, target, time, selection, *, rate=1.0, tint=(20, -18, 6), mode="motion"
    ):
        if not np.isfinite(rate) or abs(rate) > 4:
            raise ValueError("group speed must be between -4 and 4")
        ids = np.asarray(selection)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= len(self.cloud))
        ):
            raise ValueError("expected scene indices")
        speed = self.speed.copy()
        speed[ids] = (
            np.rint(speed[ids].astype(float) * rate).clip(-128, 127).astype(np.int8)
        )
        moved, gains = crossing.move(
            self.cloud, speed, self.src, self.o, self.r, time, mode=mode
        )
        base, (edit,) = locked.draw(
            moved, self.o, self.r, self.src, target, [ids], tint, gain=gains
        )
        return base, edit
