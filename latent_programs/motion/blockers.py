"""Estimate whether a fixed edit center is visible from a query camera.

All inference uses only the six-byte scene codes, calibrated cameras and
lattice address. The scores are heuristic rankings, not probabilities.
"""

import numpy as np

from .anchor import unpack


def _project(cloud, origin, radius, target, path):
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Expected positive scene radius")
    code, _ = unpack(path)
    xyz = origin + (cloud[:, :3].astype("f") - 127.5) * (radius / 128)
    center = origin + (code.astype("f") - 127.5) * (radius / 128)
    uv, z = target.project(center)
    if z <= 0 or not ((uv >= 0) & (uv < 128)).all():
        return None
    pixels, depth = target.project(xyz)
    ids = np.flatnonzero((depth > 0) & (pixels >= 0).all(1) & (pixels < 128).all(1))
    return xyz, ids, pixels[ids], uv, (z - depth[ids]) / radius


def buffer(cloud, origin, radius, target, path):
    """Control. Closest projected sample in a 3 × 3 pixel neighborhood."""
    info = _project(cloud, origin, radius, target, path)
    if info is None:
        return 0.0
    _, _, pixels, uv, gaps = info
    near = (np.abs(np.rint(pixels) - np.rint(uv)) <= 1).all(1)
    if not near.any():
        return 1.0
    return float(1 / (1 + np.exp(np.clip((gaps[near].max() - 0.015) / 0.01, -60, 60))))


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def predict(cloud, origin, radius, cams, target, path):
    """Return visibility in [0,1] and an inspectable summary of blocker votes."""
    info = _project(cloud, origin, radius, target, path)
    if info is None:
        return 0.0, {"reason": "outside"}
    xyz, ids, pixels, uv, gaps = info
    d2 = np.sum((pixels - uv) ** 2, axis=1)
    nearby = d2 < 6**2
    ids = ids[nearby]
    gaps = gaps[nearby].astype(float)
    trace = {"pixel": uv.tolist(), "samples": len(ids)}
    if not len(ids):
        return 1.0, {**trace, "reason": "no blocker observations"}
    pts = xyz[ids]
    source = cloud[ids, 5] >> 5
    centers = np.stack([cam.center for cam in cams])
    rays = _unit(pts - centers[source])
    query = _unit(pts - target.center)
    alignment = np.sum(query * rays, axis=1).clip(-1, 1)
    confidence = (cloud[ids, 5] & 31) / 31
    weight = (0.08 + confidence**2) * np.exp(-d2[nearby] / 8 - 2.5 * (1 - alignment))

    # A point gets full weight if other projected samples lie within .02
    # scene radii of its depth. Sorted prefix sums avoid quadratic memory.
    order = np.argsort(gaps, kind="stable")
    ordered = gaps[order]
    prefix = np.r_[0.0, np.cumsum(weight[order])]
    lo = np.searchsorted(ordered, gaps - 0.02)
    hi = np.searchsorted(ordered, gaps + 0.02, side="right")
    support = (prefix[hi] - prefix[lo] - weight).clip(min=0)
    weight *= 0.15 + 0.85 * np.minimum(1, support / 0.75)
    # A point well behind the edit provides little evidence either way.
    weight /= 1 + (np.maximum(0, -gaps - 0.02) / 0.04) ** 2
    ahead = 1 / (1 + np.exp(np.clip((0.015 - gaps) / 0.01, -60, 60)))
    obstruction = weight * ahead
    total = weight.sum()
    score = 1 - obstruction.sum() / (total + 0.05)
    best = int(np.argmax(obstruction))
    trace.update(
        weight=float(total),
        blocked_weight=float(obstruction.sum()),
        strongest_id=int(ids[best]),
        strongest_gap=float(gaps[best]),
        sources=len(np.unique(source)),
    )
    return float(score), trace


def summarize(scores, visible):
    """Tie-aware within-subject AUROC and fixed-threshold operating point."""
    scores = np.asarray(scores)
    visible = np.asarray(visible, dtype=bool)
    if not visible.any() or visible.all():
        raise ValueError("Both visibility states required")
    delta = scores[visible, None] - scores[~visible]
    accepted = scores >= 0.5
    return {
        "auc": float((delta > 0).mean() + 0.5 * (delta == 0).mean()),
        "predicted_visible": float(accepted.mean()),
        "true_visible": float(visible.mean()),
        "visible_recall": float(accepted[visible].mean()),
        "hidden_accepted": float(accepted[~visible].mean()),
    }


def evaluate():
    """Use only the 12 development sequences and previously recorded questions."""
    import json
    from pathlib import Path

    from . import view3d as v
    from .anchor_replay import load
    from .orbit_eval import CACHE, OUT

    records = json.loads(OUT.read_text())["scenes"]
    references = json.loads(Path("run/motion_orbit_visibility.json").read_text())[
        "scenes"
    ]
    if len(records) != 12:
        raise ValueError("Expected exactly 12 orbit development scenes")
    rows = []
    for i, (scene, ref) in enumerate(zip(records, references, strict=True)):
        assert scene["id"] == ref["id"]
        model, o, r, cameras = load(i, scene, split="orbit", cache=CACHE)
        cams = [cameras[j] for j in v.SOURCE]
        results = {"buffer": [], "blockers": []}
        for row in ref["rows"]:
            target = cameras[row["view"]]
            path = scene["traces"][row["query"]]["paths"]["pooled"]
            results["buffer"].append(buffer(model.base, o, r, target, path))
            results["blockers"].append(predict(model.base, o, r, cams, target, path)[0])
        visible = [row["visible"] for row in ref["rows"]]
        rows.append(
            {
                "id": scene["id"],
                "n": len(visible),
                **{k: summarize(vals, visible) for k, vals in results.items()},
            }
        )
    return rows


if __name__ == "__main__":
    rows = evaluate()
    for row in rows:
        print(
            row["id"],
            row["n"],
            *[round(row[m]["auc"], 3) for m in ("buffer", "blockers")],
        )
    for m in ("buffer", "blockers"):
        print(m, {k: float(np.mean([row[m][k] for row in rows])) for k in rows[0][m]})
        n = sum(r["n"] for r in rows)
        accepted = sum(round(r[m]["predicted_visible"] * r["n"]) for r in rows)
        correct = sum(
            round(r[m]["true_visible"] * r[m]["visible_recall"] * r["n"]) for r in rows
        )
        print(m, "accepted", accepted, "of", n, "correctly visible", correct)
    diff = np.array([r["blockers"]["auc"] - r["buffer"]["auc"] for r in rows])
    samples = np.random.default_rng(412).choice(diff, (10000, len(rows))).mean(1)
    print(
        "Paired AUROC gain, 95% interval, wins",
        diff.mean(),
        np.quantile(samples, [0.025, 0.975]),
        int((diff > 0).sum()),
    )
