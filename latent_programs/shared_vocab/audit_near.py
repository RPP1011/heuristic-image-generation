"""Which people can be localized by a raw search box before shape checks?

Diagnostic only. Compute both sets of proposals before opening reference data.
The two-template union permits up to twice as many boxes as a single template.
"""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np

from .generalize_study import image
from .label_targets import inventory
from .near_shape import LEVELS, grid, scans, templates
from .structural_study import assignment, box_iou, reference_masks


def probe(gray):
    grids = {h: grid(gray, h) for h in LEVELS if h <= len(gray)}
    return [
        [
            np.array([x - 0.18 * h, t, x + 0.18 * h, t + h])
            for _, x, t, h, _ in scans(gray, w, limit=15, grids=grids)
        ]
        for w in templates()
    ]


def possible(targets, proposals):
    overlaps = np.zeros((len(targets), len(proposals)))
    for a, truth in enumerate(targets):
        for b, q in enumerate(proposals):
            overlaps[a, b] = box_iou(truth, q)
    return len(assignment(overlaps))


def audit(previous, references):
    groups, small = inventory()
    reduced = set(groups["development"] + groups["reserved"])
    with (previous / "queue.jsonl").open() as f:
        low = [row["id"] for row in islice(map(json.loads, f), 26)]
    batches = {"lowest26": low, "original35": sorted(small)}
    data = {}
    for i in set(low).union(small):
        gray = cv.cvtColor(image(i, i not in reduced), cv.COLOR_RGB2GRAY)
        data[i] = (gray.shape, *probe(gray))

    refs = json.loads(references.read_bytes())
    result = {}
    for name, ids in batches.items():
        counts = Counter()
        for i in ids:
            shape, a, b = data[i]
            people = [q for q, _, _ in reference_masks(refs[str(i)], shape, 1)]
            counts["people"] += len(people)
            counts["individuals"] += sum(
                not item["iscrowd"] for item in refs[str(i)]["categories"]
            )
            for key, boxes in (("narrow", a), ("mixed", b), ("union", a + b)):
                counts[key] += possible(people, boxes)
        result[name] = dict(counts, ids=ids)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("references", type=Path)
    args = cli.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(audit(args.previous, args.references), indent=2))
