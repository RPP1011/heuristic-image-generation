"""Audit group regions independently of the non-crowd instance scoreboard."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .generalize_study import measurements
from .label_targets import categories, inventory
from .structural_study import predicted, references


def decode(segmentation):
    """Uncompressed COCO RLE counts start with background in column-major order."""
    counts = np.asarray(segmentation["counts"], dtype=np.int64)
    size = segmentation["size"]
    if counts.ndim != 1 or np.any(counts < 0) or counts.sum() != np.prod(size):
        raise ValueError("Invalid group mask")
    values = np.arange(len(counts), dtype=np.uint8) % 2
    return np.repeat(values, counts).reshape(size, order="F")


def inspect_group(ann, size, label, record, detected):
    """Compare visible same-category evidence to the whole group.

    Never infer the number of members. An individual overlapping a group
    neither proves group recognition nor earns an extra match.
    """
    mask = decode(ann["segmentation"])
    small = cv2.resize(mask.astype("f"), tuple(size), interpolation=cv2.INTER_AREA)
    union = np.zeros(small.shape, bool)
    pieces = []
    for (proposal, _), d in zip(predicted(record, label), detected, strict=True):
        union |= proposal
        intersection = float(small[proposal].sum())
        if intersection:
            pieces.append(
                {
                    "piece": d["piece"],
                    "fraction_inside": round(
                        intersection / max(1, int(proposal.sum())), 4
                    ),
                    "matched_individual": "box" in d or "mask" in d,
                }
            )
    return {
        "annotation": ann["id"],
        "role": label,
        "area": int(mask.sum()),
        "evidence": pieces,
        "covered_fraction": round(
            float(small[union].sum() / max(1e-8, small.sum())), 5
        ),
        "status": "unresolved",
    }


def audit(out, refs, classes):
    counts = Counter()
    rows = {}
    with (
        ZipFile(out / "automatic.zip") as archive,
        (out / "errors.jsonl").open() as stream,
    ):
        for rec in map(json.loads, stream):
            uid = str(rec["id"])
            ref = refs[uid]
            groups = [a for a in ref["categories"] if a["iscrowd"]]
            if not groups:
                continue
            info = json.loads(archive.read(f"{uid}/rules.json"))
            scene = json.loads(archive.read(f"{uid}/latent.json"))
            size = info["size"]
            parts = scene["structure"].get("pieces", [])
            items = [
                (part, 4 * np.asarray(t["polygon"]), {"rule": t["rule"]})
                for part, t in zip(parts, info["pieces"], strict=True)
            ]
            record = measurements(size[::-1], items)
            rows[uid] = []
            for ann in groups:
                label = classes[ann["category_id"]]
                detected = [d for d in rec["after"]["detections"] if d["role"] == label]
                r = inspect_group(ann, size, label, record, detected)
                if ann["segmentation"]["size"] != ref["size"][::-1]:
                    raise ValueError("Group and source frame sizes disagree")
                # Keep the metadata area separately. Only decoded support
                # can specify which pixels contribute to an overlap.
                r["metadata_area"] = ann["area"]
                counts["different_area"] += r["area"] != r["metadata_area"]
                rows[uid].append(r)
                counts["groups"] += 1
                counts["any_overlap"] += bool(r["evidence"])
                counts["covered_at_least_half"] += r["covered_fraction"] >= 0.5
                counts["unmatched_inside"] += any(
                    p["fraction_inside"] >= 0.5 and not p["matched_individual"]
                    for p in r["evidence"]
                )
    counts["photos"] = len(rows)
    (out / "crowds.json").write_text(
        json.dumps({"summary": counts, "photos": rows}, indent=2) + "\n"
    )
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    groups, _ = inventory()
    classes = categories(args.archive)
    refs = references(
        args.archive, {i for ids in groups.values() for i in ids}, categories=classes
    )
    print(audit(args.out, refs, classes))
