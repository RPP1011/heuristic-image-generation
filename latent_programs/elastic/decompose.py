"""Post hoc diagnosis of the energy ranking using already frozen distributions."""

import json

import numpy as np

from discovery.hidden import interval

from .data import ROOT
from .predict import METHODS
from .score import distance


def report():
    with np.load(ROOT / "predictions.npz") as f:
        names, poses, x = f["words"], f["pose"], f["masks"]
    spread = {}
    for w in sorted(set(names.tolist())):
        idx = names == w
        p = np.tile(0.81 ** poses[idx], 2)
        p /= p.sum()
        row = []
        for j in range(len(METHODS)):
            a = x[idx, j]
            samples = (
                np.concatenate([a, a[:, :, ::-1]]).reshape(len(p), -1).astype(float)
                / 16
            )
            row.append(p @ distance(samples, samples) @ p / 2)
        spread[w] = row
    result = {
        "methods": METHODS,
        "columns": ["distance_to_target", "half_distance_between_draws", "energy"],
        "half": spread,
    }
    for dataset in ("coco", "lvis"):
        terms = json.loads((ROOT / (dataset + ".json")).read_bytes())["all"]["terms"]
        s = np.stack([spread[w] for w in terms])
        e = np.stack([v["scores"] for v in terms.values()])[:, :, 0]
        data = np.stack([s + e, s, e], 2)
        result[dataset] = {
            "means": interval(data),
            "bent_minus_controls": interval(data[:, [-1]] - data[:, :-1]),
        }
    return result


if __name__ == "__main__":
    data = report()
    (ROOT / "breakdown.json").write_text(json.dumps(data, indent=1) + "\n")
    for name in ("coco", "lvis"):
        print(name, np.round(np.array(data[name]["bent_minus_controls"]), 5))
