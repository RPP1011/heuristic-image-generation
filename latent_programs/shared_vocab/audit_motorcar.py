"""Compare the vehicle search with a location-only intervention after inference.

This diagnostic is deliberately separate from the detector. The corrected box
is never stored in a latent, fed to the search, or credited to the score.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from . import motorcar_shape as mc
from .accuracy import matched_ids
from .audit_lineup import hits
from .catalog import ROOT
from .coverage_study import rate
from .generalize_study import image
from .observe import read_image
from .structural_study import reference_masks


def peaks(rgb):
    g = mc.frame(rgb)
    weights, model, _ = mc.parameters()
    raw = np.asarray(mc.scan(mc.levels(g), weights), dtype="f").reshape(-1, 12)
    return (
        g.shape,
        raw,
        mc.evaluate(mc.describe(g, mc.boxes(raw)), model) if len(raw) else [],
    )


def corrected(size, ref, truth):
    """One target at a time. Supply the box, then use only the shared outline."""
    total = Counter()
    objects = [
        a for a in ref["categories"] if a["category_id"] == 3 and not a["iscrowd"]
    ]
    for target, (box, _, _) in zip(objects, truth, strict=True):
        x, y, r, b = box
        w, h = r - x, b - y
        q = mc.lineup_shape.outline(
            "car_side" if h < 0.595 * w else "car", [(r + x) / 2, (b + y) / 2, w, h]
        )
        rows = [({"role": "car", "form": "metal"}, q, "diagnostic")]
        record = rate(rows, size, {**ref, "categories": [target]}, {"car": 3})
        for metric in ("box", "mask", "box_and_mask"):
            total["corrected_" + metric] += len(
                matched_ids(record["detections"], metric)
            )
    return total


def audit(photo, size, ref, detected):
    truth = list(reference_masks(ref, tuple(size[::-1]), 3))
    cars = [v for v in detected if v["role"] == "car"]
    result = Counter(
        photos=1,
        targets=len(truth),
        predicted=len(cars),
        joint=len(matched_ids(cars, "box_and_mask")),
    )
    if not truth:
        return result
    shape, raw, scores = photo()
    scale = np.tile(np.asarray(size) / shape[::-1], 2)
    offers = (
        [mc.lineup_shape.frame(v) * scale for v in mc.boxes(raw)] if len(raw) else []
    )
    result["smaller_than_min_width"] = sum(
        int((box[2] - box[0]) / scale[0] < min(mc.DIAMETERS)) for box, *_ in truth
    )
    result["raw_box_hits"] = hits(truth, offers)
    result["after_body_box_hits"] = hits(
        truth, [b for b, v in zip(offers, scores, strict=True) if v >= -0.85]
    )
    result.update(corrected(size, ref, truth))
    return result


def report(prior, current, cache=None):
    groups = json.loads((ROOT / "cache/coverage/splits.json").read_bytes())
    orig = set(groups["original35"])
    large = set(groups["confirmation"] + groups["extension"] + groups["additional"])
    low = {r["id"] for r in list(map(json.loads, (prior / "queue.jsonl").open()))[:26]}
    refs = json.loads((ROOT / "cache/coverage/all.json").read_bytes())
    stats = {k: Counter() for k in ["priority26", "original35", "all"]}
    for row in map(json.loads, (current / "errors.jsonl").open()):
        i = row["id"]
        rgb = image(i, i in large)

        def retrieve(uid=i, small=rgb):
            if cache is not None:
                return cache(uid)
            return peaks(
                read_image(ROOT / f"cache/contours/{uid}.jpg")
                if uid in large
                else small
            )

        counts = audit(
            retrieve, rgb.shape[1::-1], refs[str(i)], row["after"]["detections"]
        )
        stats["all"].update(counts)
        if i in orig:
            stats["original35"].update(counts)
        if i in low:
            stats["priority26"].update(counts)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(report(args.prior, args.current), indent=2))
