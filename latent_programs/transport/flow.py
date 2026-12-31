"""Score frozen partitions by predicting displacements behind a checkerboard mask."""

import json

import cv2
import numpy as np

from discovery.hidden import interval

from .data import ROOT
from .motion import CELLS, METHODS, N, split

SITES = ((CELLS.reshape(-1, 2) + 0.5) * (128 / N) - 0.5).astype("f")
HIDDEN = (CELLS.reshape(-1, 2) // 4).sum(1) % 2 == 0


def track(paths):
    old, new = [cv2.cvtColor(np.load(p), cv2.COLOR_RGB2GRAY) for p in paths]
    kwargs = {"winSize": (13, 13), "maxLevel": 2, "minEigThreshold": 0.0002}
    end, ok, e = cv2.calcOpticalFlowPyrLK(old, new, SITES, None, **kwargs)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(new, old, end, None, **kwargs)
    valid = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (e[:, 0] < 25)
    valid &= np.linalg.norm(back - SITES, axis=1) < 1.3
    valid &= ((end >= 11) & (end <= 116)).all(1)
    return valid, end - SITES


def predict(positions, observed, displacements, regions):
    # Only revealed motion enters here. All controls share sites and weights.
    delta = SITES[positions, None] - SITES[None, observed]
    d2 = (delta**2).sum(2)
    base = np.exp(-(d2 - d2.min(1, keepdims=True)) / 72)

    def smooth(w):
        return (w @ displacements) / w.sum(1, keepdims=True)

    out = [smooth(base)]
    for ids in regions.reshape(len(METHODS), -1):
        same = ids[positions, None] == ids[None, observed]
        out.append(smooth(base * (1 + 5.0 * same.astype("f"))))
    return np.stack(out, axis=1)


def summary(clip, truth, pred):
    errors = np.linalg.norm(pred - truth[:, None, :], axis=-1)
    speed = np.linalg.norm(truth, axis=-1)
    out = {}
    for k, mask in [("all", speed >= 0), ("moving", speed > 2)]:
        ids = np.unique(clip[mask])
        values = np.stack([errors, errors <= 2], axis=-1)
        x = np.array([values[mask & (clip == i)].mean(0) for i in ids])
        delta = interval(x[:, :, 0] - x[:, [-1], 0])
        out[k] = {
            "columns": ["error", "hit_2"],
            "clips": len(ids),
            "sites": int(mask.sum()),
            "mean": interval(x),
            "error_decrease": delta,
            "better": all(t[1] > 0 for t in delta[:-1]),
            "per_clip": dict(zip(ids, x.tolist(), strict=True)),
        }
    return out


def run():
    cv2.setNumThreads(1)
    paths = split()
    coverage = []
    rows = []
    with np.load(ROOT / "regions.npz") as z:
        assert z["methods"].tolist() == METHODS
        counts = z["counts"].mean(0).tolist()
        items = zip(z["clip"], z["frame"], z["regions"], strict=True)
    for key, i, regions in items:
        ok, flow = track(paths[key][i : i + 2])
        targets = np.flatnonzero(ok & HIDDEN)
        visible = np.flatnonzero(ok & ~HIDDEN)
        coverage.append([key, int(i), len(visible), len(targets)])
        if not len(visible) or not len(targets):
            continue
        p = predict(targets, visible, flow[visible], regions)
        rows.append(
            (np.repeat(key, len(p)), np.repeat(i, len(p)), targets, flow[targets], p)
        )
    clip, frame, sites, truth, pred = [
        np.concatenate(col) for col in zip(*rows, strict=True)
    ]
    methods = ["spatial", *METHODS]
    np.savez_compressed(
        ROOT / "flow.npz",
        clip=clip,
        frame=frame,
        sites=sites,
        truth=truth,
        pred=pred,
        methods=methods,
    )
    report = summary(clip, truth, pred)
    report.update(
        methods=methods,
        mean_regions=counts,
        coverage_columns=["clip", "frame", "revealed", "hidden"],
        coverage=coverage,
        candidates=int(HIDDEN.sum() * len(coverage)),
        skipped=len(coverage) - len(rows),
    )
    (ROOT / "flow.json").write_text(json.dumps(report, indent=1) + "\n")
    for k in ["all", "moving"]:
        v = report[k]
        print(k, v["sites"], v["clips"], v["better"])
        print(np.array(v["mean"])[:, :, 0].round(5))
        print(np.array(v["error_decrease"]).round(5))
    print(counts, report["skipped"])


if __name__ == "__main__":
    run()
