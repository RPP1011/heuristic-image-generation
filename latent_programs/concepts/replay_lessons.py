"""Exercise the user teaching interface on the original held fifth with opaque IDs."""

import json
from collections import defaultdict

import numpy as np

from .data import CACHE
from .index import photos
from .model import OUT, Learner, fold, keys, signed_field
from .prepare import priority


def main():
    m = Learner()
    inputs = json.loads((CACHE / "train.json").read_text())
    grids = photos(False, {"book": inputs["files"]["book"]})
    rows = defaultdict(list)
    with np.load(CACHE / "fit.npz") as data:
        for i, (src, w) in enumerate(zip(data["source"], data["word"])):
            if fold(w) == 0:
                rows[w].append((priority(src), src, i))
        x = data["x"]
        xy = data["xy"]
    saved = {}
    errors = []
    max_diff = 0.0
    for w, examples in sorted(rows.items()):
        if len(examples) < 8:
            continue
        name = f"unseen-{len(saved)}"
        assert not m.evidence(name)[0]
        trial = sorted(examples)[:8]
        for _, source, i in trial:
            grid = grids[source.split("/")[1]]
            frame, y1, x1, y2, x2 = map(int, xy[i])
            assert frame == 0
            m.teach(name, grid, (x1, y1), (x2, y2))
        # Check against the batch computation on the same eight raw pair IDs.
        sums = x[[i for _, _, i in trial]].sum(0, dtype=np.int32)
        np.testing.assert_array_equal(m.evidence(name)[1], sums)
        q = keys(sums[None], [8], m.maps[0])
        expected = signed_field(q[0], m.program["folds"][0]["full"])
        actual = m.compile(name)
        if not np.array_equal(actual, expected):
            errors.append(w)
        if not np.any(actual):
            raise AssertionError("teaching had no effect")
        saved[name] = actual
    for name, original in saved.items():
        max_diff = max(max_diff, float(np.max(np.abs(original - m.compile(name)))))
    if errors or max_diff:
        raise AssertionError(
            "online learner differs from batch or changed old bindings"
        )
    result = {
        "opaque_terms": len(saved),
        "calls": 8 * len(saved),
        "batch_mismatches": len(errors),
        "max_retained_change": max_diff,
        "nonzero_filters": len(saved),
    }
    print(result)
    (OUT / "lessons.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
