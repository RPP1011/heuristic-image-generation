"""Compare the six precomputed rankings with the primary panel measures."""

from collections import defaultdict

import numpy as np
import orjson

from discovery.hidden import interval
from distinctive.score import COLUMNS

from .data import PANELS, ROOT
from .focus import METHODS
from .score import save


def test(panel):
    prior = orjson.loads((ROOT / (panel + "-matches.json")).read_bytes())
    groups = defaultdict(list)
    with np.load(ROOT / (panel + "-focus.npz")) as f:
        assert f["methods"].tolist() == METHODS
        for (uid, w, _, base, measures), key, scores in zip(
            prior, f["keys"], f["ranks"], strict=True
        ):
            assert key.tolist() == [uid, w] and list(scores[:2]) == [base[0], base[-1]]
            groups[w].append((uid, scores, measures))
    records = {}
    for w, rows in sorted(groups.items()):
        chosen = [
            sorted(rows, key=lambda r, j=j: (-r[1][j], int(r[0])))[:3]
            for j in range(len(METHODS))
        ]
        records[w] = {
            "n": len(rows),
            "top": [[r[0] for r in top] for top in chosen],
            "means": [np.mean([r[2] for r in top], 0).tolist() for top in chosen],
        }
    x = np.stack([r["means"] for r in records.values()])
    contrasts = interval(x[:, [-1]] - x[:, :-1])
    return {
        "methods": METHODS,
        "columns": COLUMNS,
        "terms": len(records),
        "short": {k: r["n"] for k, r in records.items() if r["n"] < 3},
        "means": interval(x),
        "differences": contrasts,
        "passed": all(r[0][1] > 0 and r[1][1] > 0 for r in contrasts),
        "records": records,
    }


if __name__ == "__main__":
    for p in PANELS:
        d = test(p)
        save(p + "-focus", d)
        print(
            p,
            d["short"],
            d["passed"],
            np.round(np.array(d["means"])[:, :, 0] * 100, 2),
            flush=True,
        )
        print("vs isolation", np.round(np.array(d["differences"])[1, :2] * 100, 2))
