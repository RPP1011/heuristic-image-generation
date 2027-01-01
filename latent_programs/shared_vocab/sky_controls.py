"""Recheck fitted sky against perturbations and corrected band estimates.

Run on unpadded frames separately from the COCO and independent sky scoring.
The correction enters only the comparison arm, never the saved scene.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from .audit_sky import mask, overlap, reference
from .generalize_study import image
from .label_targets import inventory
from .sky_cells import HERE, fit
from .sky_shape import polygon, search


def scan(gray):
    result = {}
    for key, frame in [
        ("native", gray),
        ("flip", gray[:, ::-1]),
        ("blur", cv.GaussianBlur(gray, (3, 3), 0.65)),
        ("light", cv.convertScaleAbs(gray, alpha=1.1)),
    ]:
        hit = next(search(frame), None)
        if hit:
            _, parts, *detail = hit
            q = parts[0][1].copy()
            if key == "flip":
                q[:, 0] = gray.shape[1] - 1 - q[:, 0]
            rule = detail[0]["sky_rule"] if detail else "previous"
            result[key] = (rule, q)
    return result


def summarize(rows):
    marks = json.loads((HERE / "sky_review.json").read_bytes())
    perturbations = {k: Counter() for k in ["flip", "blur", "light"]}
    correction = {}
    for uid, g, data in rows:
        native = data.get("native")
        for key, counts in perturbations.items():
            counts["photos"] += 1
            if key in data:
                counts["proposed"] += 1
                if native:
                    a, b = (mask(g.shape, o[1]) for o in [native, data[key]])
                    counts["retained"] += int(overlap(a, b) >= 0.5)
                else:
                    counts["new"] += 1
        if str(uid) not in marks:
            continue
        mark = marks[str(uid)]
        truth = reference(g.shape, mark)
        if not truth.any():
            continue
        # Replacing the grid alone retains all checks on the original pixels.
        corrected = np.where(reference((10, 10), mark), 3.0, -3.0)
        counts = correction.setdefault(native[0] if native else "controls", Counter())
        counts["marked"] += 1
        estimated = fit(g, corrected)
        if estimated is not None:
            counts["accepted_with_corrected_grid"] += 1
            iou = overlap(mask(g.shape, polygon(estimated)), truth)
            counts["matched_with_corrected_grid"] += int(iou >= 0.5)
    return {"perturbations": perturbations, "corrected_grid": correction}


def full():
    groups, _ = inventory()
    for group in groups.values():
        for uid in group:
            g = cv.cvtColor(image(uid, uid > 87207), cv.COLOR_RGB2GRAY)
            yield uid, g, scan(g)


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit", type=Path)
    args = cli.parse_args()
    result = summarize(full())
    (args.audit / "sky_controls.json").write_text(json.dumps(result, indent=2) + "\n")
