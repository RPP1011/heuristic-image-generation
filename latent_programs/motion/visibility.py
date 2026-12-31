"""Fixed one-step visibility forecasts and separate observed-transition tests.

RGB prediction stops at t. The assisted model also sees range at t. Detection
waits for RGB at t+1. Only the evaluation code uses the simulator's poses,
instance IDs, destination range and flow.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from .cohesion import POINTS, sample
from .edit import quantize
from .forecast import norm
from .geometry import rotations
from .match import displacement
from .occlude import _disagreement, metrics
from .pilot import interval
from .source import get, scenes
from .support import lift
from .surface import project_tracks

_TIMES = range(1, 23)
_CONTROLS = ("fast", "slow", "edge", "overlap")

# Evaluate a disk of potential competitors around each current cell center.
_Y, _X = np.mgrid[-10:11, -10:11]
_DISK = _X**2 + _Y**2 <= 100
_OFFSET = np.stack((_X[_DISK], _Y[_DISK]), axis=1).astype(np.float32)
_NEIGHBORS = (POINTS[:, None, :] + _OFFSET).astype(int)
_INSIDE = ((_NEIGHBORS >= 0) & (_NEIGHBORS < 128)).all(axis=-1)
_XI, _YI = _NEIGHBORS.clip(0, 127).transpose(2, 0, 1)
_STATIC = np.exp(-(_OFFSET**2).sum(axis=1) / (2 * 2.5**2)) * _INSIDE


def overlap(velocity):
    """Projected proximity kernel from quarter-pixel velocity at each pixel."""
    v = velocity[2::4, 2::4].reshape(-1, 2)
    relative = _OFFSET + velocity[_YI, _XI] - v[:, None, :]
    dist2 = np.einsum("ijk,ijk->ij", relative, relative)
    return np.exp(-dist2 / (2 * 2.5**2)) * _INSIDE


def forecast(previous, present):
    """RGB-only scores plus relative proximity for the separate depth test."""
    velocity = quantize(displacement(previous, present)).astype("f") / 4
    pressure = overlap(velocity)
    speed = norm(velocity[2::4, 2::4]).ravel()
    color = np.rint(present.astype("f") * (31 / 255))
    return {
        "fast": speed,
        "slow": -speed,
        "edge": _disagreement(color)[2::4, 2::4].ravel(),
        "overlap": np.maximum(pressure - _STATIC, 0).sum(axis=1),
    }, pressure


def ordered(pressure, current_range):
    """Count likely blockers. Hold their relative range order fixed for one step."""
    current = current_range[2::4, 2::4].reshape(-1, 1)
    surrounding = current_range[_YI, _XI]
    nearer = surrounding < 0.98 * current
    farther = surrounding > 1.02 * current
    return {
        "static_depth": (nearer * _STATIC).sum(axis=1),
        "moving_depth": (nearer * pressure).sum(axis=1),
        "reversed_depth": (farther * pressure).sum(axis=1),
    }


def detect(present, later):
    """Retrospective RGB-only evidence. Requires the next observed frame."""
    forward = (
        quantize(-displacement(later, present)[2::4, 2::4]).astype("f").reshape(-1, 2)
        / 4
    )
    xy = POINTS + forward
    backward = quantize(sample(-displacement(present, later), xy)).astype("f") / 4
    cycle = norm(forward + backward)
    rgb = present[2::4, 2::4].reshape(-1, 3).astype("f")
    color = np.abs(rgb - sample(later.astype("f"), xy)).mean(axis=1)
    return {
        "cycle": cycle,
        "photometric": color,
        "combined": 0.5 * (cycle / (1 + cycle) + color / (24 + color)),
    }


def _range(scene, t, ids):
    """Expected next radial range, including when hidden. Scoring only."""
    index = np.maximum(1, ids).astype(int) - 1
    rot = rotations(scene["quat"])
    ray_depth = scene["depth"][t, 2::4, 2::4].ravel()
    xyz = lift(POINTS, ray_depth, scene["focal"], scene["pose"][t], rot[t])
    centers = scene["centers"]
    attitudes = scene["attitudes"]

    def local(points, step):
        rotation = rotations(attitudes[:, step])[index]
        return np.einsum("ij,ijk->ik", points - centers[index, step], rotation)

    initial = local(xyz, t)
    camera = local(scene["pose"][t + 1], t + 1)
    world = np.einsum(
        "ij,ikj->ik", initial - camera, rotations(attitudes[:, t + 1])[index]
    )
    facing = (world @ rot[t + 1])[:, 2] < 0
    return norm(initial - camera), facing


def _labels(scene, t):
    path, visible, ids = project_tracks(scene, t, 1)
    xy = path[0]
    expected, facing = _range(scene, t, ids)
    moving = scene["dynamic"][ids]
    inside = moving & facing & ((xy >= 0) & (xy <= 127)).all(axis=1)
    seg = scene["seg"][t + 1]
    depth = scene["depth"][t + 1]

    def closer(x, y):
        return (seg[y, x] > 0) & (depth[y, x] < 0.98 * expected)

    x, y = np.rint(xy).astype(int).clip(0, 127).T
    pos = inside & closer(x, y)
    neg = inside & visible[0]
    strict = pos.copy()
    left, top = np.floor(xy).astype(int).clip(0, 127).T
    for dy, dx in np.ndindex((2, 2)):
        strict &= closer((left + dx).clip(max=127), (top + dy).clip(max=127))
    groups = {
        "primary": pos | neg,
        "strict": strict | neg,
        "other": (pos & (seg[y, x] != ids)) | neg,
    }
    true_flow = scene["flow"][t, 2::4, 2::4].reshape(-1, 2)
    check = norm(xy - POINTS - true_flow)[moving]
    return pos, groups, check, int(moving.sum()), int(inside.sum())


def evaluate(scene):
    scores = {}
    for t in _TIMES:
        rgb = scene["rgb"]
        basic, pressure = forecast(rgb[t - 1], rgb[t])
        depth = ordered(pressure, scene["depth"][t])
        observed = detect(rgb[t], rgb[t + 1])
        for group, values in (
            ("rgb", basic),
            ("assisted", depth),
            ("detection", observed),
        ):
            for name, score in values.items():
                scores.setdefault(group, {}).setdefault(name, []).append(score)
    truth, sets, check, moving, inside = zip(*[_labels(scene, t) for t in _TIMES])
    events = np.concatenate(truth)
    row = {
        "id": scene["id"],
        "moving": sum(moving),
        "inside": sum(inside),
        "flow_check_px": float(np.median(np.concatenate(check)))
        if sum(moving)
        else None,
    }
    for name in sets[0]:
        mask = np.concatenate([m[name] for m in sets])
        target = events[mask]
        result = {"events": int(target.sum()), "points": len(target)}
        if 0 < target.sum() < len(target):
            result["scores"] = {
                group: {
                    method: metrics(np.concatenate(values)[mask], target)
                    for method, values in methods.items()
                }
                for group, methods in scores.items()
            }
        row[name] = result
    return row


def summary(rows, group):
    results = [r[group] for r in rows]
    valid = [r for r in results if "scores" in r]
    out = {
        "clips": len(rows),
        "scored_clips": len(valid),
        "events": sum(r["events"] for r in results),
        "points": sum(r["points"] for r in results),
    }
    if not valid:
        return out
    scores = [v["scores"] for v in valid]
    mean = {
        family: {
            name: {
                m: float(np.mean([s[family][name][m] for s in scores])) for m in fields
            }
            for name, fields in methods.items()
        }
        for family, methods in scores[0].items()
    }
    out["mean"] = mean
    out["best_rgb"] = max(_CONTROLS, key=lambda k: mean["rgb"][k]["auc"])
    for fam, key in (("rgb", out["best_rgb"]), ("assisted", "static_depth")):
        diff = [
            s["assisted"]["moving_depth"]["auc"] - s[fam][key]["auc"] for s in scores
        ]
        out["vs_" + fam] = {
            "gain": float(np.mean(diff)),
            "ci": interval(diff),
            "clips_improved": sum(d > 0 for d in diff),
        }
    return out


def study(shard):
    if shard not in (2, 5):
        raise ValueError("only development 2 and confirmation 5")
    digest = get("test", shard)
    rows = [evaluate(s) for s in scenes("test", shard, diagnostic=True)]
    return {
        "shard": shard,
        "sha256": digest,
        "per_clip": rows,
        "moving": sum(r["moving"] for r in rows),
        "inside": sum(r["inside"] for r in rows),
        **{key: summary(rows, key) for key in ("primary", "strict", "other")},
    }


def save(dev, fresh):
    if {r["id"] for r in dev["per_clip"]} & {r["id"] for r in fresh["per_clip"]}:
        raise ValueError("duplicate IDs across shards")
    r = fresh["primary"]
    passed = (
        r["events"] >= 30
        and r["scored_clips"] >= 8
        and r["vs_rgb"]["gain"] >= 0.05
        and r["vs_rgb"]["ci"][0] > 0
        and r["vs_assisted"]["ci"][0] > 0
    )
    report = {
        "development": dev,
        "fresh": fresh,
        "gate_pass": passed,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "times": list(_TIMES),
    }
    Path("run/motion_visibility.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Pass", passed)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    save(study(2), study(5))
