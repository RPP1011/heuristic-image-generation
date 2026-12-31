"""Compare gesture selection against both controls without modifying the earlier runs."""

import json

import cv2

from distinctive.lessons import run
from quality.report import LABELS, collect, galleries
from recurrence.report import pairs
from seams.gallery import compare
from seams.report import changes

from .data import PARENT, ROOT
from .studio import MODELS, TITLES

if __name__ == "__main__":
    title = "Gesture area"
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
