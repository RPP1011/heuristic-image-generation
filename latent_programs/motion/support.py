"""Post-hoc calibration on past simulator measurements, no fitted weights.

The privileged variants answer how much accurate tracking could be worth.
A held-out point cannot itself be one of the three chosen correspondences.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from .forecast import PIXELS, norm, options
from .geometry import GRID, rotations
from .pilot import TIMES, interval, masks
from .source import scenes


def lift(xy, depth, f, pos, r):
    ray = np.column_stack(((xy - 63.5) * [1, -1], np.full(len(xy), -f)))
    return (ray * (depth / norm(ray))[:, None]) @ r.T + pos


def rigid(source, target):
    """Least squares proper rotation and translation using row vectors."""
    u, _, v = np.linalg.svd((source - source.mean(0)).T @ (target - target.mean(0)))
    rotation = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
    return rotation, target.mean(0) - source.mean(0) @ rotation


def supports(xy):
    # Seed centrally and spread the other two points over the surface.
    i = norm(xy - xy.mean(0)).argmin()
    j = norm(xy - xy[i]).argmax()
    line = xy[j] - xy[i]
    area = np.abs((xy - xy[i]) @ np.array([-line[1], line[0]]))
    k = area.argmax()
    if area[k] < 4:
        return None
    return np.array([i, j, k])


def sparse(past, obs):
    p, q = past["pose"], past["quat"]
    r = rotations(q)
    f = past["focal"]
    a, b = past["seg"]
    dep, d = past["depth"]
    back = past["back"]
    # Exclude evaluation cells. Keep support points with a same-ID
    # 2x2 footprint at the previous instant for bilinear depth.
    prev = PIXELS + back
    valid = ((prev >= 0) & (prev < 127)).all(-1)
    x, y = np.floor(prev.clip(0, 126)).astype(int).transpose(2, 0, 1)
    for dy in (0, 1):
        for dx in (0, 1):
            valid &= a[y + dy, x + dx] == b
    valid[2::4, 2::4] = False
    prev_depth = cv2.remap(dep, prev, None, cv2.INTER_LINEAR)
    labels = b[2::4, 2::4]
    available = np.zeros_like(labels, bool)
    fields = {k: obs["forecast"].copy() for k in ("rgb_group", "one", "three", "rigid")}
    for ident in np.unique(labels):
        if ident == 0:
            continue
        mask = labels == ident
        # Instance membership only. Can correct ownership rescue RGB tracks?
        good = mask & obs["valid"]
        if good.any():
            fields["rgb_group"][mask] = np.median(obs["flow"][good], axis=0)
        pts = valid & (b == ident)
        if pts.sum() < 3:
            continue
        xy = PIXELS[pts]
        idx = supports(xy)
        if idx is None:
            continue
        available[mask] = True
        u = xy[idx]
        v = prev[pts][idx]
        fields["one"][mask] = (u - v)[0]
        fields["three"][mask] = np.median(u - v, axis=0)
        old = lift(v, prev_depth[pts][idx], f, p[0], r[0])
        current = lift(u, d[pts][idx], f, p[1], r[1])
        rot, shift = rigid(old, current)
        surface = lift(GRID[mask], d[2::4, 2::4][mask], f, p[1], r[1])
        camera = (surface @ rot + shift - (2 * p[1] - p[0])) @ (r[1] @ r[0].T @ r[1])
        xy = camera[:, :2] * [-f, f] / camera[:, 2:] + 63.5
        fields["rigid"][mask] = xy - GRID[mask]
    return fields, available


def diagnostic(scene, t):
    _, fields, obs = options(scene["rgb"][t - 2 : t + 1])
    past = {k: scene[k][t - 1 : t + 1] for k in ("pose", "quat", "seg", "depth")}
    past.update(back=scene["back"][t], focal=scene["focal"])
    sparse_fields, available = sparse(past, obs)
    preds = {
        "fixed": fields[-1],
        "velocity": obs["flow"],
        "dense": -past["back"][2::4, 2::4],
        **sparse_fields,
    }
    truth, _, regions = masks(scene, t)
    return preds, truth, regions, available


def measure(scene):
    groups = {}
    for t in TIMES:
        preds, truth, regions, avail = diagnostic(scene, t)
        errors = norm(np.stack(list(preds.values()), axis=2) - truth[:, :, None])
        for k, mask in {
            "dynamic": regions["dynamic"],
            "supported": avail & regions["dynamic"],
            "hidden": regions["hidden"],
        }.items():
            groups.setdefault(k, []).append(errors[mask])
    out = {"id": scene["id"]}
    for k, rows in groups.items():
        x = np.concatenate(rows)
        if len(x):
            out[k] = {
                "points": len(x),
                **dict(zip(preds, x.astype(float).mean(0).tolist())),
            }
    return out


def main():
    cv2.setNumThreads(1)
    rows = [measure(s) for i in (0, 1) for s in scenes("test", i, diagnostic=True)]
    report = {"per_clip": rows}
    for k in ("dynamic", "supported", "hidden"):
        data = [r[k] for r in rows if k in r]
        avg = {
            j: float(np.mean([r[j] for r in data])) for j in data[0] if j != "points"
        }
        report[k] = {
            "mean": avg,
            "clips": len(data),
            "points": sum(r["points"] for r in data),
            "gain_ci": {
                j: interval([r["fixed"] - r[j] for r in data])
                for j in avg
                if j != "fixed"
            },
        }
        print(k, report[k])
    Path("run/motion_support.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
