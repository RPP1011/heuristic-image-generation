"""Apply a new outline to each contributor. Change only material in the last fit."""

import json
from functools import lru_cache, partial

import cv2
import numpy as np

from affinity.fit import fit_groups, material, pool
from contours.fit import view as observe
from knowledge.fetch import digest
from recurrence.data import ROOT as PRIOR

from .data import CACHE, ROOT, SHAPE
from .material import surface


def view(record):
    uid, event = record
    return observe(
        record, lambda *_: np.load(CACHE / "support" / f"{uid}-{event[0]}.npy")
    )


def term(item, *, method):
    cv2.setNumThreads(1)
    word, sources = item

    @lru_cache(maxsize=20)
    def get(uid):
        return view((uid, (word, 0.0)))

    result = []
    for row in sources:
        group = [
            (get(uid), flip)
            for uid, flip in zip(row["sources"], row["mirror"], strict=True)
        ]
        out = pool(group, surface=method)
        assert all(row[k] == out[-1][k] for k in ("sources", "mirror"))
        assert out[-1]["min_weight"] > 0
        result.append(out)
    return word, result


def invariant(name):
    with np.load(SHAPE / (name + ".npz")) as a, np.load(ROOT / (name + ".npz")) as b:
        for k in ("words", "bindings", "contexts"):
            assert np.array_equal(a[k], b[k])
        assert np.array_equal(a["params"][..., 7:], b["params"][..., 7:])
        return len(a["words"])


def snapshot():
    return {
        str(p): digest(p)
        for p in (
            ROOT / "fit.json",
            ROOT / "weights.json",
            SHAPE / "base.npz",
            ROOT / "base.npz",
        )
    }


def main():
    SHAPE.mkdir(exist_ok=True)
    for name in ("base", "lessons"):
        sources = json.loads((PRIOR / (name + "-sources.json")).read_bytes())
        for output, method in ((SHAPE, material), (ROOT, surface)):
            fit_groups(sources, name, output, partial(term, method=method))
        print("invariant", name, invariant(name), flush=True)
        if name == "base":
            before = snapshot()
    assert snapshot() == before
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")


if __name__ == "__main__":
    main()
