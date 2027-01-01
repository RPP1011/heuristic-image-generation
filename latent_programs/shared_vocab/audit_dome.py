"""Measure where umbrella inference fails, after saving automatic predictions.

The location-only intervention uses one isolated arch per supplied target.
No target geometry is passed to the image encoder or the saved predictions.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import dome_shape
from .accuracy import matched_ids
from .audit_lineup import hits
from .catalog import ROOT
from .coverage_study import rate
from .generalize_study import image
from .structural_study import reference_masks


def corrected(size, ref, truth):
    """Give a fixed, level arch the correct bounding rectangle, including occlusions."""
    total = Counter()
    targets = [
        v for v in ref["categories"] if v["category_id"] == 28 and not v["iscrowd"]
    ]
    for target, (box, _, _) in zip(targets, truth, strict=True):
        x, y, right, bottom = box
        width = right - x
        q = dome_shape.polygon(
            [0, x + width * 0.5, bottom, width, (bottom - y) / width, 0]
        )
        record = rate(
            [({"role": "umbrella", "form": "fabric"}, q, "diagnostic")],
            size,
            {**ref, "categories": [target]},
            {"umbrella": 28},
        )
        total["corrected_joint"] += len(
            matched_ids(record["detections"], "box_and_mask")
        )
    return total


def audit(rgb, ref, detected):
    size = rgb.shape[1::-1]
    items = [v for v in detected if v["role"] == "umbrella"]
    truth = list(reference_masks(ref, tuple(size[::-1]), 28))
    counts = Counter(
        photos=1,
        targets=len(truth),
        predicted=len(items),
        joint=len(matched_ids(items, "box_and_mask")),
    )
    if not truth:
        return counts
    raw = dome_shape.profiles(rgb)
    proposals = []
    above = []
    for row in raw:
        q = dome_shape.polygon(row)
        bounds = np.r_[q.min(0), q.max(0)]
        proposals.append(bounds)
        if row[3] >= 24:
            above.append(bounds)
    counts["narrower_than_24"] = sum(int(box[2] - box[0] < 24) for box, *_ in truth)
    counts["raw_box_hits"] = hits(truth, proposals)
    counts["wide_box_hits"] = hits(truth, above)
    counts.update(corrected(size, ref, truth))
    return counts


def report(prior, current):
    groups = json.loads((ROOT / "cache/coverage/splits.json").read_bytes())
    orig = set(groups["original35"])
    large = set(groups["confirmation"] + groups["extension"] + groups["additional"])
    low = {r["id"] for r in list(map(json.loads, (prior / "queue.jsonl").open()))[:26]}
    refs = json.loads((ROOT / "cache/coverage/all.json").read_bytes())
    stats = {k: Counter() for k in ["priority26", "original35", "all"]}
    for row in map(json.loads, (current / "errors.jsonl").open()):
        uid = row["id"]
        counts = audit(
            image(uid, uid in large), refs[str(uid)], row["after"]["detections"]
        )
        stats["all"].update(counts)
        if uid in orig:
            stats["original35"].update(counts)
        if uid in low:
            stats["priority26"].update(counts)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(report(args.prior, args.current), indent=2))
