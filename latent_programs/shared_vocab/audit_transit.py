"""Compare automatic pieces to unmarked photo surveys, separate from COCO scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .profile_shape import HERE
from .replay_labels import project
from .structural_study import assignment, box_iou


def compare(rows, role, notes):
    """Use the full signal housing, including its attached parts, as one candidate."""
    boxes = []
    for j, (part, q, _) in enumerate(rows):
        if part.get("role") != role:
            continue
        if role == "bowl_rim" and (
            "parent" not in part or rows[part["parent"]][0].get("role") != "bowl"
        ):
            continue
        children = [(child, r) for child, r, _ in rows if child.get("parent") == j]
        points = (
            np.vstack([q] + [r for _, r in children])
            if role == "traffic_light"
            else np.asarray(q)
        )
        bounds = np.r_[points.min(0), points.max(0)]
        visors = sum(child.get("role") == "signal_visor" for child, _ in children)
        boxes.append((j, bounds, visors))
    scores = np.zeros((len(boxes), len(notes)))
    for i, (_, box, _) in enumerate(boxes):
        for j, note in enumerate(notes):
            scores[i, j] = box_iou(box, np.asarray(note[:4]))
    matches = assignment(scores)
    counts = Counter(
        photos=1, reviewed=len(notes), predicted=len(boxes), hits=len(matches)
    )
    if role == "traffic_light":
        counts.update(
            reviewed_visors=sum(n[4] for n in notes),
            predicted_visors=sum(n[2] for n in boxes),
            matched_with_visible_visors=sum(notes[j][4] > 0 for _, j in matches),
            equal_nonzero_counts=sum(
                notes[j][4] == boxes[i][2] > 0 for i, j in matches
            ),
        )
    return counts, [[boxes[i][0], j, round(float(scores[i, j]), 4)] for i, j in matches]


def audit(path):
    notes = json.loads((HERE / "transit_review.json").read_bytes())
    reviewed = {}
    with ZipFile(path) as archive:
        for role, photos in notes.items():
            report = {}
            totals = Counter()
            for uid, marks in photos.items():
                scene = json.loads(archive.read(f"{uid}/latent.json"))
                rules = json.loads(archive.read(f"{uid}/rules.json"))
                replay = project(scene, rules["size"])
                measured = [
                    (part, r["polygon"], r["rule"])
                    for (part, _, _), r in zip(replay, rules["pieces"], strict=True)
                ]
                counts, pairs = compare(measured, role, marks)
                test, other = compare(replay, role, marks)
                counts["integer_hits"] = test["hits"]
                totals.update(counts)
                report[uid] = {
                    "counts": counts,
                    "matches": pairs,
                    "integer_matches": other,
                }
            reviewed[role] = {"counts": totals, "photos": report}
    return reviewed


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    report = audit(args.folder / "automatic.zip")
    (args.folder / "transit_parts.json").write_text(json.dumps(report, indent=2) + "\n")
    for key, value in report.items():
        print(key, value["counts"])
