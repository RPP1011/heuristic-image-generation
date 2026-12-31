"""All conditions and words in frozen order, including every failure."""

import itertools
import json

import cv2

from quality.report import LABELS, collect, galleries
from recurrence.report import pairs
from seams.gallery import compare
from seams.report import changes

from .data import ROOT
from .studio import MODELS

CAPTIONS = ["Previous", "Constrain size", "Also fit gradients"]


def main():
    cv2.setNumThreads(1)
    compare(
        "Size and appearance    /    First six scenes",
        [m.ROOT for m in MODELS],
        CAPTIONS,
        ROOT,
    )
    pairs(ROOT, MODELS, CAPTIONS, "Size and appearance")
    for a, b in itertools.pairwise(MODELS):
        result = {
            "fields": LABELS,
            "groups": collect(b.ROOT, a.ROOT),
            "outline": changes(a, b),
        }
        if b == MODELS[-1]:
            assert result["outline"]["mean"] == [0.0] * 3
        (b.ROOT / "report.json").write_text(json.dumps(result, indent=1) + "\n")
        print(b.ROOT, result["outline"]["mean"], flush=True)
        galleries(b.ROOT, a.ROOT)


if __name__ == "__main__":
    main()
