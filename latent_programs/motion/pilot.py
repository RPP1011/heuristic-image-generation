"""A bounded RGB-only fitting trial, separate geometry diagnostics and controls."""

import json
from pathlib import Path

import cv2
import numpy as np
import scipy

from .forecast import CONTEXTS, NAMES, norm, options, select, switches, update
from .geometry import GRID, assisted, project, rotations
from .source import SHARDS, get, name, scenes

TIMES = range(2, 24, 4)
SIZES = (1, 3, 10)
RUN = Path("run")


def fit(clips):
    sums = np.zeros((np.prod(CONTEXTS), 1 + len(NAMES)))
    ids = []
    snapshots = {}
    for i, scene in enumerate(clips, 1):
        ids.append(scene["id"])
        for t in TIMES:
            update(sums, scene["rgb"][t - 2 : t + 2])
        if i in SIZES:
            snapshots[f"n{i}"] = sums.copy()
    if len(ids) != 10:
        raise ValueError("expected exactly ten training clips")
    policies = {k: switches(s) for k, s in snapshots.items()}
    np.savez_compressed(
        RUN / "motion_policy.npz",
        names=NAMES,
        **snapshots,
        **{k + "_table": v for k, v in policies.items()},
    )
    return ids, policies


def pairs(rgb, seg, dynamic, obs):
    """At a dynamic anchor, which of two equidistant points shares its ID?"""
    color = np.rint(rgb.reshape(32, 4, 32, 4, 3).mean((1, 3)) * 31 / 255)
    motion = obs["flow"] - obs["camera"]
    scores = []
    for axis in (0, 1):

        def side(x, d, axis=axis):
            return np.roll(x, d, axis=axis)

        a, b = side(seg, 2), side(seg, -2)
        idx = np.indices(seg.shape)[axis]
        ok = dynamic & (idx >= 2) & (idx < 30) & ((a == seg) ^ (b == seg))
        if not ok.any():
            continue

        def diff(x, a=a, ok=ok, side=side):
            # Positive if the correct neighbor is closer
            return (
                (norm(x - side(x, -2)) - norm(x - side(x, 2)))
                * np.where(a == seg, 1, -1)
            )[ok]

        c = diff(color)
        m = diff(motion)
        scrambled = diff(np.roll(motion, (13, 11), axis=(0, 1)))
        scores.append(np.stack((c, m, c + 4 * m, c + 4 * scrambled), -1))
    if not scores:
        return np.zeros((0, 4))
    return 0.5 + 0.5 * np.sign(np.concatenate(scores))


def masks(scene, t):
    seg = scene["seg"][t, 2::4, 2::4]
    truth = scene["flow"][t, 2::4, 2::4]
    dynamic = scene["dynamic"][seg]
    xy = np.rint(GRID + truth).astype(int)
    inside = ((xy >= 0) & (xy < 128)).all(-1)
    x, y = xy.clip(0, 127).transpose(2, 0, 1)
    changed = scene["seg"][t + 1, y, x] != seg
    return (
        truth,
        seg,
        {
            "dynamic": dynamic,
            "static": (seg > 0) & ~dynamic,
            "hidden": dynamic & inside & changed,
            "visible": dynamic & inside & ~changed,
        },
    )


def evaluate(scene, policies):
    parts = []
    errors = {}
    for t in TIMES:
        state, fields, obs = options(scene["rgb"][t - 2 : t + 1])
        preds = dict(zip(NAMES, fields))
        preds.update({k: select(table, state, fields) for k, table in policies.items()})
        p, q = scene["pose"], scene["quat"]
        d = scene["depth"][t, 2::4, 2::4]
        f = scene["focal"]
        preds["camera3d"], preds["residual3d"] = assisted(
            d, f, p[t - 1 : t + 1], q[t - 1 : t + 1], obs
        )
        # The following uses future camera information for calibration only.
        r = rotations(q)
        preds["oracle_pose"] = project(d, f, p[t], r[t], p[t + 1], r[t + 1])
        truth, seg, regions = masks(scene, t)
        parts.append(pairs(scene["rgb"][t], seg, regions["dynamic"], obs))
        e = norm(np.stack(list(preds.values())) - truth).transpose(1, 2, 0)
        for k, mask in regions.items():
            errors.setdefault(k, []).append(e[mask])
    errors["pairs"] = parts
    row = {"id": scene["id"], "counts": {}}
    for k, x in errors.items():
        values = np.concatenate(x)
        row["counts"][k] = len(values)
        keys = ("color", "motion", "both", "shifted") if k == "pairs" else tuple(preds)
        row[k] = dict(zip(keys, values.mean(0).tolist())) if len(values) else {}
    return row


def interval(values):
    rng = np.random.default_rng(1703)
    means = rng.choice(values, (10000, len(values))).mean(-1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def summarize(rows):
    report = {}
    for k in rows[0]["counts"]:
        clips = [r[k] for r in rows if r[k]]
        report[k] = {
            "clips": len(clips),
            "points": sum(r["counts"][k] for r in rows),
            "mean": {key: float(np.mean([c[key] for c in clips])) for key in clips[0]},
        }
    mean = report["dynamic"]["mean"]
    fixed = min(NAMES, key=mean.get)
    diff = [r["dynamic"][fixed] - r["dynamic"]["n10"] for r in rows if r["dynamic"]]
    gain = 1 - mean["n10"] / mean[fixed]
    lo, hi = interval(diff)
    report["gate"] = {
        "control": fixed,
        "reduction": gain,
        "ci_pixels": [lo, hi],
        "scale": bool(gain >= 0.05 and lo > 0),
    }
    report["pairs"]["gain_ci"] = interval(
        [r["pairs"]["both"] - r["pairs"]["color"] for r in rows if r["pairs"]]
    )
    return report


def main():
    cv2.setNumThreads(1)
    RUN.mkdir(exist_ok=True)
    hashes = {name(*k): get(*k) for k in SHARDS}
    ids, policies = fit(scenes("train", 0))
    rows = [evaluate(s, policies) for split, i in SHARDS[1:] for s in scenes(split, i)]
    if len({r["id"] for r in rows}) != 31:
        raise ValueError("expected 31 distinct test clips")
    report = {
        "sha256": hashes,
        "train": ids,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "summary": summarize(rows),
        "per_scene": rows,
    }
    print(json.dumps(report["summary"], indent=2))
    (RUN / "motion_pilot.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
