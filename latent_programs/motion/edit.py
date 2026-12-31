"""Route a 4x4 cell edit into a new codec grid. No targets enter motion estimation."""

import json
from pathlib import Path

import cv2
import numpy as np

from .forecast import norm
from .geometry import GRID
from .match import displacement
from .pilot import TIMES, interval, masks
from .source import scenes
from .track import observe


def quantize(v):
    return np.rint(v * 4).clip(-128, 127).astype(np.int8)


def encode_motion(previous, present):
    return quantize(displacement(previous, present)[2::4, 2::4])


def destinations(v):
    return np.floor((GRID + v) / 4).astype(int)


def apply_edit(next_grid, motion, cell_xy, delta=(8, -8, 0)):
    """Return an edited copy and a reversible trace, or skip a predicted exit."""
    x, y = cell_xy
    if not (0 <= x < 32 and 0 <= y < 32):
        raise ValueError("source cell is outside the image")
    v = motion[y, x].astype(float) / 4
    u, w = np.floor((GRID[y, x] + v) / 4).astype(int)
    edited = next_grid.copy()
    trace = {"from": [int(x), int(y)], "pixels": v.tolist(), "to": None}
    if 0 <= u < 32 and 0 <= w < 32:
        before = edited[w, u, :3].astype(int)
        after = np.clip(before + delta, 0, 31)
        edited[w, u, :3] = after
        trace.update(to=[int(u), int(w)], before=before.tolist(), after=after.tolist())
    return edited, trace


def measure(s):
    records = []
    for t in TIMES:
        x = s["rgb"][t - 2 : t + 1]
        dense = displacement(*x[1:])[2::4, 2::4]
        q = quantize(dense).astype(float) / 4
        proposals = [np.zeros_like(q), observe(x)["forecast"], dense, q]
        truth, _, regions = masks(s, t)
        target = destinations(truth)
        ok = regions["visible"] & ((target >= 0) & (target < 32)).all(-1)
        hits = [(destinations(p) == target).all(-1) for p in proposals]
        records.append(np.stack([*hits, norm(q - truth)], -1)[ok])
    values = np.concatenate(records)
    return {
        "id": s["id"],
        "points": len(values),
        **dict(
            zip(
                ("unchanged", "fixed", "dense", "two_bytes", "epe"),
                values.mean(0).tolist(),
            )
        ),
    }


def main():
    cv2.setNumThreads(1)
    rows = [measure(s) for s in scenes("test", 2)]
    report = {
        "per_clip": rows,
        "points": sum(r["points"] for r in rows),
        "clips": len(rows),
        "mean": {
            k: float(np.mean([r[k] for r in rows]))
            for k in rows[0]
            if k not in ("id", "points")
        },
        "gain_ci": interval([r["two_bytes"] - r["fixed"] for r in rows]),
    }
    print(report["mean"], report["gain_ci"], report["points"])
    Path("run/motion_edit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
