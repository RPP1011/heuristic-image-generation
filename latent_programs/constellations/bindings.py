"""Pair all poses by training-word and source order. Resample words as units."""

import json
from collections import defaultdict

import numpy as np

from discovery.hidden import interval
from recurrence.data import ROOT as PRIOR

from .data import ROOT


def study():
    by_word = defaultdict(list)
    for phase in ["base", "lessons"]:
        with (
            np.load(PRIOR / (phase + ".npz")) as a,
            np.load(ROOT / (phase + ".npz")) as b,
        ):
            assert np.array_equal(a["words"], b["words"])
            for w, prev, current in zip(
                a["words"], a["bindings"], b["bindings"], strict=True
            ):
                row = []
                for ids in [prev, current]:
                    cells = np.bincount(ids.ravel())[1:]
                    assert cells.min() > 0
                    p = cells / cells.sum()
                    row.append([len(cells), p.max(), 1 / (p @ p)])
                by_word[str(w)].append(row)
    poses = np.concatenate(list(by_word.values()))
    words = np.stack([np.mean(v, 0) for v in by_word.values()])
    return {
        "columns": ["count", "largest_share", "effective_count"],
        "methods": ["previous", "matched"],
        "poses": len(poses),
        "words": len(words),
        "median": np.median(poses, 0).tolist(),
        "mean": interval(words),
        "change": interval(words[:, 1] - words[:, 0]),
        "rows": by_word,
    }


if __name__ == "__main__":
    out = study()
    (ROOT / "bindings.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["median"], out["change"])
