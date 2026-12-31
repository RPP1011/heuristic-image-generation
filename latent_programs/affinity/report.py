"""Full generation diagnostics against the original defocused model."""

import json

import cv2
import numpy as np

from contours import focus
from contours.report import silhouettes
from discovery.hidden import interval
from quality.generate import ROOT as PRIOR
from quality.report import LABELS, collect, galleries

from .generate import ROOT, plan

if __name__ == "__main__":
    cv2.setNumThreads(1)
    report = {
        "silhouettes": silhouettes((focus.plan, plan)),
        "fields": LABELS,
        "groups": collect(ROOT, focus.ROOT),
        "coco_validation": interval(np.load(PRIOR / "validation.npz")["features"]),
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    galleries(ROOT, focus.ROOT)
