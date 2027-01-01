"""One-to-one checks against independent head-center estimates in selected photos.

The reviewers saw unmarked RGB images with pixel rulers. Coordinates represent
head center and estimated width. They do not describe a pixel mask.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .contour_heads import ATTACHED
from .object_shapes import (
    DISTANT_RULE,
    FELLOW_RULE,
    FLANK_RULE,
    GATHER_RULE,
    MARCH_RULE,
    NEIGHBOR_RULE,
    OUTLINE_RULE,
    PEDESTRIAN_RULE,
    PROFILE_RULE,
    STANCE_RULE,
)
from .profile_shape import HERE
from .structural_study import assignment, box_iou


def match(predicted, notes):
    # Require a plausible diameter and a center error <= 35% of marked width.
    # Optimize match count first and the normalized center distance second.
    centers = np.zeros((len(predicted), len(notes)))
    boxes = np.zeros_like(centers)
    for i, (_, shape, _) in enumerate(predicted):
        left, top = shape.min(0)
        right, bottom = shape.max(0)
        for j, (x, y, width) in enumerate(notes):
            error = (
                np.linalg.norm([(left + right) * 0.5 - x, (top + bottom) * 0.5 - y])
                / width
            )
            if 0.60 <= (right - left) / width <= 1.5:
                centers[i, j] = max(0, 1 - error / 0.70)
            # Approximate the vertical extent from width for this secondary check.
            approx = np.array(
                [x - 0.5 * width, y - 0.6 * width, x + 0.5 * width, y + 0.6 * width]
            )
            boxes[i, j] = box_iou(np.array([left, top, right, bottom]), approx)
    return assignment(centers), assignment(boxes)


def check(path, review_file="profile_review.json"):
    review = json.loads((HERE / review_file).read_bytes())
    source_rule = (
        NEIGHBOR_RULE
        if review_file in ("group_review.json", "pair_review.json")
        else PROFILE_RULE
    )
    if review_file == "stance_review.json":
        source_rule = STANCE_RULE
    sources = {source_rule}
    if review_file == "upright_review.json":
        sources = {ATTACHED, DISTANT_RULE}
    if review_file == "gather_review.json":
        sources = {GATHER_RULE}
    fitting = json.loads((HERE / "shoulder_marks.json").read_bytes())
    rule_by_file = {
        "road_review.json": PEDESTRIAN_RULE,
        "march_review.json": MARCH_RULE,
        "outline_review.json": OUTLINE_RULE,
        "flank_review.json": FLANK_RULE,
        "fellows_review.json": FELLOW_RULE,
    }
    if review_file in rule_by_file:
        sources = {rule_by_file[review_file]}
        fitting = set(review["fit_photos"])
        review = review["reviews"]
    photos = {}
    total = Counter()
    outside = Counter()
    with ZipFile(path) as z:
        for uid, notes in review.items():
            pieces = json.loads(z.read(f"{uid}/latent.json"))["structure"].get(
                "pieces", []
            )
            rules = json.loads(z.read(f"{uid}/rules.json"))["pieces"]
            estimates = [
                (k, np.array(r["polygon"]), r["rule"] in sources)
                for k, (p, r) in enumerate(zip(pieces, rules, strict=True))
                if p.get("role") == "person_head"
            ]
            centers, boxes = match(estimates, notes)
            counts = Counter(
                photos=1,
                reviewed=len(notes),
                predicted=len(estimates),
                center_hits=len(centers),
                approx_box_hits=len(boxes),
                new_heads=sum(int(n) for _, _, n in estimates),
                new_center_hits=sum(int(estimates[i][2]) for i, _ in centers),
                new_approx_box_hits=sum(int(estimates[i][2]) for i, _ in boxes),
                two_or_more_centers=int(len(centers) >= 2),
                two_or_more_reviewed=int(len(notes) >= 2),
            )
            photos[uid] = {
                "counts": dict(counts),
                "matched_centers": [[estimates[i][0], j] for i, j in centers],
                "missed_heads": sorted(
                    set(range(len(notes))) - {j for _, j in centers}
                ),
                "unmatched_predictions": [
                    e[0]
                    for k, e in enumerate(estimates)
                    if k not in {i for i, _ in centers}
                ],
            }
            total.update(counts)
            if uid not in fitting:
                outside.update(counts)
    return {"all": dict(total), "outside_new_fit": dict(outside), "photos": photos}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument(
        "--angle",
        action="store_true",
        help="use the separate 135-photo review of changed profiles and controls",
    )
    sample.add_argument(
        "--group",
        action="store_true",
        help="use the 180-photo review of additions and removals",
    )
    sample.add_argument(
        "--pair",
        action="store_true",
        help="use the 18-photo review of head pairs and controls",
    )
    sample.add_argument(
        "--stance",
        action="store_true",
        help="use the independent 90-photo stance survey",
    )
    sample.add_argument(
        "--upright",
        action="store_true",
        help="check heads on connected figures and smaller standing people",
    )
    sample.add_argument(
        "--gather",
        action="store_true",
        help="check small standing figures against the independent head review",
    )
    sample.add_argument(
        "--road",
        action="store_true",
        help="check the pedestrian rule on the separate 40-photo survey",
    )
    sample.add_argument(
        "--outline",
        action="store_true",
        help="check head centers in the separate 72-photo outline review",
    )
    sample.add_argument(
        "--flank",
        action="store_true",
        help="check the separate 60-photo review of heads and controls",
    )
    sample.add_argument(
        "--fellows",
        action="store_true",
        help="check the 60-photo review of additional people and controls",
    )
    args = parser.parse_args()
    review = "angle_review.json" if args.angle else "profile_review.json"
    destination = "angles.json" if args.angle else "people.json"
    if args.group:
        review, destination = "group_review.json", "groups.json"
    if args.pair:
        review, destination = "pair_review.json", "pairs.json"
    if args.stance:
        review, destination = "stance_review.json", "stances.json"
    if args.upright:
        review, destination = "upright_review.json", "upright_heads.json"
    if args.gather:
        review, destination = "gather_review.json", "gather_heads.json"
    if args.road:
        review, destination = "road_review.json", "road_heads.json"
    if args.outline:
        review, destination = "outline_review.json", "outline_heads.json"
    if args.flank:
        review, destination = "flank_review.json", "flank_current.json"
    if args.fellows:
        review, destination = "fellows_review.json", "fellows_current.json"
    report = check(args.folder / "automatic.zip", review)
    print(report["all"], report["outside_new_fit"])
    (args.folder / destination).write_text(json.dumps(report, indent=2) + "\n")
