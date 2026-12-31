"""Which neighboring cells actually overturned the local motif?"""

import numpy as np

from assemblies.relations import OFF
from discovery.hidden import interval
from quality.data import BASE

from .data import ROOT
from .generate import vocabulary
from .score import save

FIELDS = [
    "cells",
    "changed",
    "lost_detail",
    "gained_detail",
    "zero_gain_before",
    "zero_gain_after",
    "mean_abs_gain_before",
    "mean_abs_gain_after",
    "mean_advantage_on_changed",
]
BINS = ["all", "zero", "weak", "strong"]


def advantage(links, local, winner):
    total = np.zeros(local.shape, "f")
    n = len(local)
    for k, (y, x) in enumerate(OFF):
        s = np.s_[max(y, 0) : n + min(y, 0), max(x, 0) : n + min(x, 0)]
        p = np.s_[max(-y, 0) : n - max(y, 0), max(-x, 0) : n - max(x, 0)]
        total[s] += links[local[p], k, winner[s]] - links[local[p], k, local[s]]
    return 0.18 * total


def report():
    with np.load(BASE / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    rows = {}
    with np.load(ROOT / "without-votes.npz") as raw:
        for word, modes in vocabulary().items():
            terms = []
            for (state, _, _), alt in zip(modes, raw[word], strict=True):
                active = state[..., 7] >= 16
                winner = state[..., 0]
                local = alt[..., 0]
                gain = abs(state[..., 4:7])
                before = abs(alt[..., 1:])
                wins = advantage(links, local, winner)
                changed = winner != local
                assert (wins[changed] >= -1e-5).all()
                terms.append(
                    np.stack(
                        [
                            changed,
                            before.max(2),
                            gain.max(2),
                            before.mean(2),
                            gain.mean(2),
                            wins,
                        ],
                        axis=-1,
                    )[active]
                )
            changed, a, b, x, y, v = np.vstack(terms).T
            row = rows[word] = {}
            for k, mask in zip(
                BINS, [a >= 0, a == 0, (a > 0) & (a <= 2), a > 2], strict=True
            ):
                if not mask.any():
                    continue
                hit = mask & (changed > 0)
                row[k] = [
                    int(mask.sum()),
                    float(changed[mask].mean()),
                    float(((a[mask] > 0) & (b[mask] == 0)).mean()),
                    float(((a[mask] == 0) & (b[mask] > 0)).mean()),
                    float((a[mask] == 0).mean()),
                    float((b[mask] == 0).mean()),
                    float(x[mask].mean()),
                    float(y[mask].mean()),
                    float(v[hit].mean()) if hit.any() else None,
                ]
    out = {}
    for k in BINS:
        records = [d[k] for d in rows.values() if k in d]
        out[k] = {
            "terms": len(records),
            "cells": sum(d[0] for d in records),
            "stats": interval(np.array([d[1:-1] for d in records])),
            "advantage": interval(
                np.array([d[-1] for d in records if d[-1] is not None])
            ),
        }
    return {"fields": FIELDS, "rows": rows, "results": out}


if __name__ == "__main__":
    data = report()
    save("votes", data)
    for k, v in data["results"].items():
        print(k, v["terms"], v["cells"], np.round(np.array(v["stats"])[:, 0], 4))
