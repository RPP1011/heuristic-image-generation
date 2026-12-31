"""All conditions and words in frozen order, including every failure."""

import itertools
import json
from collections import defaultdict

import cv2
import numpy as np

from contours.generate import draw
from discovery.hidden import interval
from discovery.review import tasks
from quality.report import LABELS, collect, galleries
from recurrence.report import pairs
from seams.gallery import compare

from .data import FIXED, ROOT
from .generate import index
from .studio import TITLES


def changes(old, new):
    with np.load(ROOT / "predictions.npz") as f:
        masks = f["masks"] >= 8
        records = dict(
            zip(zip(f["words"], f["pose"], f["draw"], strict=True), masks, strict=True)
        )
    groups = defaultdict(list)
    rows = {}
    for key, (_, words, seed) in tasks().items():
        for j, w in enumerate(words[::2]):
            k = words[: 2 * j : 2].count(w)
            i, _ = draw(w, seed, k, MODELS[0].vocabulary()[w])
            d = index(w, seed, k)
            profiles = records[w, i, d]
            a, b = [
                profiles[{ROOT: 3, FIXED: 1}.get(model.ROOT, 0)] for model in (old, new)
            ]
            v = float(1 - (a & b).sum() / (a | b).sum())
            groups[w].append(v)
            rows[f"{key}/{j}"] = [w, i, d, v]
    return {
        "mean": interval(np.array([np.mean(v) for v in groups.values()])),
        "records": rows,
    }


from .studio import MODELS

CAPTIONS = TITLES


def main(models=MODELS, captions=CAPTIONS, title="Bending a shared mesh"):
    root = models[-1].ROOT
    cv2.setNumThreads(1)
    compare(
        title + "    /    First six scenes",
        [m.ROOT for m in models],
        captions,
        root,
    )
    pairs(root, models, captions, title)
    for a, b in itertools.pairwise(models):
        result = {
            "fields": LABELS,
            "groups": collect(b.ROOT, a.ROOT),
            "outline": changes(a, b),
        }
        if b == models[-1]:
            result["versus_previous"] = changes(models[0], b)
        (b.ROOT / "report.json").write_text(json.dumps(result, indent=1) + "\n")
        print(b.ROOT, result["outline"]["mean"], flush=True)
        galleries(b.ROOT, a.ROOT)


if __name__ == "__main__":
    main()
