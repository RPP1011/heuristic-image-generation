"""Test whether a static pair score predicts common motion among tracked sites."""

import json

import numpy as np

from discovery.hidden import interval

from .data import OUT
from .features import response
from .motion import collect


def auc(score):
    pos, neg = score
    other = np.sort(neg)
    a = np.searchsorted(other, pos, side="left")
    b = np.searchsorted(other, pos, side="right")
    return float(np.mean((a + b) / (2 * len(neg))))


def compare(values, weights):
    if values is None:
        return None
    x = values.reshape(-1, values.shape[-1])
    color = -np.linalg.norm(np.expm1(x[:, :2]) * [8, 7], axis=1)
    scores = [color, response(x, weights["endpoint"]), response(x, weights["full"])]
    return [auc(s.reshape(2, -1)) for s in scores]


def main():
    weights = json.loads((OUT / "weights.json").read_text())
    data = {}
    means = []
    for name, bins in collect("test"):
        rows = [compare(x, weights) for x in bins]
        valid = [v for v in rows if v is not None]
        if valid:
            means.append(np.mean(valid, axis=0))
        data[name] = {
            "counts": [v.shape[1] if v is not None else 0 for v in bins],
            "auc": rows,
        }
    x = np.stack(means)
    report = {
        "methods": ["color", "endpoint", "full"],
        "n": len(x),
        "auc": interval(x),
        "gain": interval(x[:, [-1]] - x),
        "clips": data,
    }
    (OUT / "motion.json").write_text(json.dumps(report, indent=1) + "\n")
    print(len(x), np.round(report["auc"], 4), np.round(report["gain"], 4))


if __name__ == "__main__":
    main()
