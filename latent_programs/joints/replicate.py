"""Post-hoc transfer to exactly the same points observed in four unused cameras."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .data import FRESH, frames
from .draw import transform
from .observe import capture, unproject
from .score import surface, truth


def compare(name):
    # Draw one common set from source views 8-11, outside every tested prefix.
    views = list(frames(name, "start", n=12, color=False))[8:]
    x = np.concatenate([unproject(d, p, f, step=8)[0] for _, p, f, d in views])
    d = [
        cKDTree(surface(name, "start", kind)).query(x, distance_upper_bound=0.045)[0]
        for kind in ("dynamic", "static")
    ]
    actual = d[0] < d[1]
    static = d[1] < d[0]
    r, t = truth(name)
    dest = x @ r.T + t
    rows = {}
    for n in (2, 4, 8):
        fit = np.load(f"run/joint_{name}_{n}.npz")
        source = capture(name, "start", n)[0][:, :3]
        active = np.unpackbits(fit["active"])[: len(source)].astype(bool)
        gap, index = cKDTree(source).query(x)
        # Unseen points without nearby support retain their original location.
        keep = active[index] & (gap < 0.045)
        row = {
            "supported": float(np.mean(gap[actual] < 0.045)),
            "leakage": float(keep[static].mean()),
            "recall": float(keep[actual].mean()),
        }
        for field, code in (
            ("still", np.zeros(6)),
            ("slide", fit["slide"]),
            ("joint", fit["code"]),
        ):
            output = transform(x, keep, code)
            row[field] = float(np.linalg.norm((output - dest)[actual], axis=1).mean())
        rows[str(n)] = row
    return {"count": int(actual.sum()), "methods": rows}


def main():
    records = {name: compare(name) for name in FRESH}
    summary = {
        n: {
            key: float(np.mean([r["methods"][n][key] for r in records.values()]))
            for key in rows
        }
        for n, rows in records[FRESH[0]]["methods"].items()
    }
    print(summary)
    Path("run/joint_transfer.json").write_text(
        json.dumps({"summary": summary, "objects": records}, indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
