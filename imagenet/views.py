"""Audit all validation passes including inference-only trials with NumPy."""

from pathlib import Path
import json
import numpy as np
from analyze import paired, correct


def compare():
    base = np.load("new_rows.npz")
    y = base["truth"]
    prior = np.load("prior_rows.npz")
    assert np.array_equal(y, prior["truth"])
    old = correct(prior["final"], y)
    one = correct(base["final"], y)
    report = {}
    for label in ["dense", "jitter"]:
        path = Path(label + "_rows.npz")
        if not path.exists():
            continue
        q = np.load(path)
        assert np.array_equal(q["truth"], y)
        preds = q["final"]
        assert preds.shape == (50000, 5) and preds.min() >= 0 and preds.max() < 1000
        assert (np.diff(np.sort(preds, axis=1), axis=1) > 0).all()
        mask = correct(preds, y)
        changes = np.bincount(y[mask[0]], minlength=1000) - np.bincount(
            y[old[0]], minlength=1000
        )
        report[label] = dict(
            counts=[int(a.sum()) for a in mask],
            vs_previous=paired(old[0], mask[0]),
            vs_single=paired(one[0], mask[0]),
            better=int((changes > 0).sum()),
            tied=int((changes == 0).sum()),
            worse=int((changes < 0).sum()),
        )
    if "dense" in report and "jitter" in report:
        a = correct(np.load("dense_rows.npz")["final"], y)[0]
        b = correct(np.load("jitter_rows.npz")["final"], y)[0]
        report["jitter"]["vs_dense"] = paired(a, b)
    return report


if __name__ == "__main__":
    r = compare()
    print(json.dumps(r, indent=2))
    Path("views.json").write_text(json.dumps(r, indent=2) + "\n")
