"""Locate bottlenecks on a fixed queue after inference. Proposals earn no object credit."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from . import lineup_shape as ls
from .accuracy import matched_ids
from .generalize_study import image, splits
from .structural_study import box_iou, matches, reference_masks


def observations(gray):
    room, weights, local, _ = ls.parameters()
    score = float(ls.evaluate(ls.context(gray).astype("f").astype(float), room))
    direct = ls.search(gray, weights, local)
    flipped = ls.search(cv.flip(gray, 1), weights, local)
    boxes = []
    paired = []
    for left, right, reverse in [(direct, flipped, False), (flipped, direct, True)]:
        for name, x, y, d, _, _ in left:
            u = gray.shape[1] - x
            rect = ls.frame(ls.extent(name, u if reverse else x, y, d))
            boxes.append(rect)
            if any(
                min(d, e) >= 0.67 * max(d, e) and np.hypot(u - a, y - b) <= 0.33 * d
                for _, a, b, e, *_ in right
            ):
                paired.append(rect)
    proposed = ls.detect(gray)
    accepted = {"car": [], "dining_table": []}
    for k, q, _ in proposed:
        pts = q * gray.shape[::-1]
        accepted[k].append(np.r_[pts.min(0), pts.max(0)])
    return score, boxes, paired, accepted


def hits(truth, proposals):
    matrix = np.zeros((len(truth), len(proposals)))
    for i, (bounds, *_) in enumerate(truth):
        for j, q in enumerate(proposals):
            matrix[i, j] = box_iou(bounds, q)
    return matches(matrix)


def report(prior, current):
    base, small = splits()
    original = set(base["development"] + base["reserved"])
    priority = {
        r["id"] for r in list(map(json.loads, (prior / "queue.jsonl").open()))[:26]
    }
    records = {}
    for uid in sorted(small | priority):
        gray = cv.cvtColor(image(uid, uid not in original), cv.COLOR_RGB2GRAY)
        records[uid] = (gray.shape, *observations(gray))
    refs = json.loads(Path("cache/coverage/all.json").read_bytes())
    final = {
        r["id"]: r["after"]["detections"]
        for r in map(json.loads, (current / "errors.jsonl").open())
    }
    result = {}
    for name, pool in [("original35", small), ("priority26", priority)]:
        values = Counter(photos=len(pool))
        for uid in pool:
            shape, scene, boxes, paired, accepted = records[uid]
            for role, idx in [("car", 3), ("dining_table", 67)]:
                truth = list(reference_masks(refs[str(uid)], shape, idx))
                values[role + "_instances"] += len(truth)
                if role == "car":
                    possible = hits(truth, boxes)
                    values["car_peak_boxes"] += possible
                    values["car_in_context"] += possible if scene >= 0.9 else 0
                    values["car_with_opposite_peak"] += (
                        hits(truth, paired) if scene >= 0.9 else 0
                    )
                values[role + "_proposed_box_hits"] += hits(truth, accepted[role])
                selected = [v for v in final[uid] if v["role"] == role]
                values[role + "_all_rules_predictions"] += len(selected)
                values[role + "_all_rules_joint_hits"] += len(
                    matched_ids(selected, "box_and_mask")
                )
        result[name] = dict(values)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior", type=Path)
    cli.add_argument("current", type=Path)
    args = cli.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(report(args.prior, args.current), indent=2))
