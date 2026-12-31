"""Compare signed edge selection against both earlier controls."""

import json

import cv2

from contrastive.data import ROOT as PARENT
from distinctive.lessons import run
from quality.report import LABELS, collect, galleries
from recurrence.report import pairs
from seams.gallery import compare
from seams.report import changes

from .data import ROOT
from .studio import MODELS, TITLES

if __name__ == "__main__":
    title = "Edge ownership"
    cv2.setNumThreads(1)
    compare(title + "    /    First six scenes", [m.ROOT for m in MODELS], TITLES, ROOT)
    pairs(ROOT, MODELS, TITLES, title)
    out = {
        "fields": LABELS,
        "groups": collect(ROOT, PARENT),
        "outline": changes(*MODELS[1:]),
        "versus_previous": changes(MODELS[0], MODELS[-1]),
    }
    (ROOT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    galleries(ROOT, PARENT)
    run(folder=ROOT, title=title)
