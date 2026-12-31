"""Forecast likely occlusion from two observations. No fitted parameters.

Run with python -m motion.occlude. The tracker and all predictor inputs stop
at the present. Only the evaluation path accesses simulated labels.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .edit import encode_motion
from .forecast import norm
from .geometry import GRID
from .pilot import TIMES, interval, masks
from .source import get, scenes


def collisions(velocity):
    """How much closer do other projected cell centers get in one step?"""
    xy = GRID.reshape(-1, 2)
    dest = xy + velocity.reshape(-1, 2)
    i, j = cKDTree(dest).query_pairs(8, output_type="ndarray").T

    def overlap(p):
        return np.exp(-((p[i] - p[j]) ** 2).sum(axis=1) / (2 * 3**2))

    # Same translation everywhere leaves the native cell spacing unchanged.
    gain = np.maximum(overlap(dest) - overlap(xy), 0)
    count = np.bincount(i, gain, len(xy)) + np.bincount(j, gain, len(xy))
    return count.reshape(32, 32)


def _disagreement(field):
    padded = np.pad(field, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w = field.shape[:2]
    total = np.zeros((h, w), np.float32)
    for dy, dx in np.ndindex((3, 3)):
        if (dy, dx) != (1, 1):
            total += norm(field - padded[dy : dy + h, dx : dx + w])
    return total / 8


def risk(motion, reverse, colors):
    """Use two signed quarter-pixel vector grids and current RGB5 pixels."""
    velocity = motion.astype(np.float32) / 4
    prior = (GRID - velocity - 2) / 4
    # reverse is attached to previous cells and points toward the past.
    back = cv2.remap(
        reverse.astype(np.float32) / 4,
        prior,
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    scores = {
        "speed": norm(velocity),
        "collision": collisions(velocity),
        "disagreement": _disagreement(velocity),
        "cycle": norm(velocity + back),
        "edge": _disagreement(colors.astype(np.float32))[2::4, 2::4],
    }
    # Saturating votes. Half-response at 1 cell, half a nearby overlap,
    # 1 pixel of local/cycle mismatch, or 4 steps of RGB5 color distance.
    speed = scores["speed"] / (4 + scores["speed"])
    pressure = scores["collision"] / (0.5 + scores["collision"])
    jump = scores["disagreement"] / (1 + scores["disagreement"])
    cycle = scores["cycle"] / (1 + scores["cycle"])
    edge = scores["edge"] / (4 + scores["edge"])
    scores["motion_only"] = (speed + pressure + jump) / 3
    scores["rule"] = (speed + pressure + jump + cycle + edge) / 5
    return scores


def predict(previous, present):
    """Return uncalibrated rankings on the 32x32 grid, using RGB through t."""
    motion = encode_motion(previous, present)
    reverse = encode_motion(present, previous)
    colors = np.rint(present.astype(np.float32) * (31 / 255)).astype(np.uint8)
    return risk(motion, reverse, colors)


def metrics(scores, events):
    """Tie-aware AUROC, step average precision and a fractional 10% budget."""
    _, indices = np.unique(scores, return_inverse=True)
    total = np.bincount(indices.ravel())[::-1]
    hits = np.bincount(indices.ravel(), weights=events.astype(float))[::-1]
    misses = total - hits
    pos = hits.sum()
    neg = misses.sum()
    if not pos or not neg:
        raise ValueError("both outcomes are required")
    wins = (hits * (neg - misses.cumsum() + 0.5 * misses)).sum()
    ap = (hits * hits.cumsum() / total.cumsum()).sum() / pos
    budget = 0.1 * len(events)
    fraction = ((budget - total.cumsum() + total) / total).clip(0, 1)
    alerts = (hits * fraction).sum()
    return {
        "auc": float(wins / (pos * neg)),
        "ap": float(ap),
        "precision10": float(alerts / budget),
        "recall10": float(alerts / pos),
    }


def _interior(seg):
    kernel = np.ones((3, 3), np.uint8)
    pure = cv2.dilate(seg, kernel) == cv2.erode(seg, kernel)
    pure[[0, -1], :] = False
    pure[:, [0, -1]] = False
    return pure & (seg != 0)


def _labels(scene, t):
    truth, _, regions = masks(scene, t)
    eligible = regions["hidden"] | regions["visible"]
    x, y = np.rint(GRID + truth).astype(int).clip(0, 127).transpose(2, 0, 1)
    source = _interior(scene["seg"][t])[2::4, 2::4]
    dest = _interior(scene["seg"][t + 1])[y, x]
    return (
        regions["hidden"],
        eligible,
        eligible & source & dest,
        eligible & (scene["seg"][t + 1, y, x] != 0),
    )


def evaluate(scene, extra=False):
    preds = [predict(*scene["rgb"][t - 1 : t + 1]) for t in TIMES]
    fields = {key: np.stack([p[key] for p in preds]) for key in preds[0]}
    hidden, all_points, strict, objects = map(
        np.stack, zip(*[_labels(scene, t) for t in TIMES])
    )
    row = {"id": scene["id"]}
    groups = {"primary": all_points, "interior": strict}
    if extra:
        groups["object_destination"] = objects
    for name, mask in groups.items():
        events = hidden[mask]
        result = {"points": len(events), "events": int(events.sum())}
        if events.any() and not events.all():
            result["scores"] = {
                key: metrics(values[mask], events) for key, values in fields.items()
            }
        row[name] = result
    return row


def summarize(rows, group):
    data = [r[group] for r in rows]
    both = [d for d in data if "scores" in d]
    result = {
        "clips": len(data),
        "scored_clips": len(both),
        "points": sum(d["points"] for d in data),
        "events": sum(d["events"] for d in data),
    }
    if not both:
        return result
    result["mean_prevalence"] = float(
        np.mean([d["events"] / d["points"] for d in both])
    )
    scores = [d["scores"] for d in both]
    result["mean"] = {
        k: {
            field: float(np.mean([s[k][field] for s in scores]))
            for field in scores[0][k]
        }
        for k in scores[0]
    }
    gains = [s["rule"]["auc"] - s["speed"]["auc"] for s in scores]
    result["auc_gain"] = float(np.mean(gains))
    result["auc_gain_ci"] = interval(gains)
    result["clips_improved"] = sum(v > 0 for v in gains)
    for name, baseline in (
        ("edge", [s["edge"]["auc"] for s in scores]),
        ("slow", [1 - s["speed"]["auc"] for s in scores]),
    ):
        diffs = [s["rule"]["auc"] - v for s, v in zip(scores, baseline)]
        result["vs_" + name] = {
            "baseline_auc": float(np.mean(baseline)),
            "gain": float(np.mean(diffs)),
            "gain_ci": interval(diffs),
        }
    return result


def study(shard):
    if shard not in (2, 4):
        raise ValueError("shards 2 and 4 only")
    sha = get("test", shard)
    rows = [evaluate(scene, extra=shard == 4) for scene in scenes("test", shard)]
    groups = ["primary", "interior"]
    if shard == 4:
        groups.append("object_destination")
    return {
        "shard": shard,
        "sha256": sha,
        "per_clip": rows,
        **{k: summarize(rows, k) for k in groups},
    }


def save(dev, fresh):
    if {r["id"] for r in dev["per_clip"]} & {r["id"] for r in fresh["per_clip"]}:
        raise ValueError("overlap between development and confirmation")
    r = fresh["primary"]
    passed = r.get("auc_gain", 0) >= 0.05 and r["auc_gain_ci"][0] > 0
    out = {
        "development": dev,
        "fresh": fresh,
        "gate_pass": passed,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "times": list(TIMES),
    }
    Path("run/motion_occlude.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print("Pass:", passed)
    for split in (dev, fresh):
        print(split["shard"], split["primary"], split["interior"])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    save(study(2), study(4))
