"""Separate scale failures from context failures on earlier low-coverage scenes.

These counts allow an oracle to choose among all measured contours. They
are diagnostic only and are never used in recognition or the scorecard.
"""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np

from .bezel_shape import context
from .cluster_shape import parameters, proposed
from .generalize_study import image
from .label_targets import inventory
from .structural_study import assignment, box_iou, rectangle, reference_masks
from .terrain_shape import evaluate


def probe(gray, factor):
    work = cv.resize(gray, None, fx=factor, fy=factor)
    for *_, path in proposed(work):
        q = np.rint((path + 0.5) * 16 / factor - 8).astype("i")
        mask = cv.fillPoly(np.zeros_like(gray), [q], 1, shift=4).astype(bool)
        yield rectangle(mask), mask


def possible(people, candidates):
    boxes = np.zeros((len(people), len(candidates)))
    masks = np.zeros_like(boxes)
    for j, (bounds, source, _) in enumerate(people):
        for k, (rect, target) in enumerate(candidates):
            boxes[j, k] = box_iou(rect, bounds)
            if boxes[j, k] >= 0.5:
                masks[j, k] = (source & target).sum() / max(1, (source | target).sum())
    return len(assignment(boxes)), len(assignment(masks))


def audit(previous, references):
    groups, small = inventory()
    reduced = set(groups["development"] + groups["reserved"])
    with (previous / "queue.jsonl").open() as f:
        low = [row["id"] for row in islice(map(json.loads, f), 26)]
    batches = {"lowest26": low, "original35": sorted(small)}
    checks = parameters()[0]["sports"]["context"]
    probes = {}
    for i in set(low).union(small):
        g = cv.cvtColor(image(i, i not in reduced), cv.COLOR_RGB2GRAY)
        passes = evaluate(context(g), checks) > 1.15
        probes[i] = g.shape, passes, list(probe(g, 1)), list(probe(g, 2))

    refs = json.loads(references.read_bytes())
    with (previous / "errors.jsonl").open() as f:
        labels = {
            r["id"]: r["expected"] for r in map(json.loads, f) if r["id"] in probes
        }
    totals = {}
    for name, ids in batches.items():
        counts = Counter(pass_context=0, default_past_context=0, both_past_context=0)
        classes = Counter()
        for i in ids:
            shape, passes, regular, extra = probes[i]
            people = list(reference_masks(refs[str(i)], shape, 1))
            classes.update(labels[i].values())
            counts["persons"] += len(people)
            if passes:
                counts["pass_context"] += len(people)
            for (x, y, r, b), _, _ in people:
                counts["short"] += int(b - y < 19)
                counts["narrow"] += int(r - x < 8)
                counts["below_at_least_one_minimum"] += int(b - y < 19 or r - x < 8)
            for tag, paths in [("default", regular), ("both", regular + extra)]:
                boxes, hits = possible(people, paths)
                counts[tag + "_boxes"] += boxes
                counts[tag + "_joint_possible"] += hits
                if passes:
                    counts[tag + "_past_context"] += hits
        totals[name] = dict(counts, classes=dict(classes), ids=ids)
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("references", type=Path)
    args = cli.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(audit(args.previous, args.references), indent=2))
