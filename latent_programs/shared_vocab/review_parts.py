"""Compare named pieces to each reviewed supplemental region at input scale.

The scene can have multiple contributions at one pixel, so a review of a
single requested part uses its own footprint before other pieces obscure it.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .catalog import ROOT
from .label_targets import rectangle
from .structural_study import assignment


def mask(size, xy):
    points = np.asarray(xy)
    points = rectangle(xy) if points.size == 4 else points.reshape(-1, 2)
    raster = np.zeros(size[::-1], "u1")
    cv2.fillPoly(raster, [np.rint((points - 0.5) * 256).astype("i4")], 1, shift=8)
    return raster.astype(bool)


def compare(parts, trace, notes):
    size = trace["size"]
    detections = defaultdict(list)
    targets = defaultdict(list)
    for i, (p, row) in enumerate(zip(parts, trace["pieces"], strict=True)):
        if "role" in p:
            detections[p["role"]].append((i, mask(size, row["polygon"])))
    report = []
    for j, (role, kind, coords, *link) in enumerate(notes):
        # Reserve group regions for a group-level test. An individual polygon
        # cannot satisfy one, even if it covers the entire group.
        if kind == "group":
            targets[role + "_group"].append((j, mask(size, coords)))
        else:
            targets[role].append((j, mask(size, coords)))
        report.append(
            {
                "note": j,
                "role": role,
                "parent": link[0] if link else None,
                "status": "group_pending" if kind == "group" else "missing_role",
            }
        )
    for name, expected in targets.items():
        actual = detections[name]
        if not actual:
            continue
        weights = np.array(
            [
                [(m & q).sum() / max(1, (m | q).sum()) for _, q in actual]
                for _, m in expected
            ]
        )
        for j, _ in expected:
            report[j]["status"] = "unmatched"
        for a, b in assignment(weights):
            j = expected[a][0]
            idx = actual[b][0]
            obj = report[j]
            actual_parent = parts[idx].get("parent")
            parent = (
                parts[actual_parent].get("role") if actual_parent is not None else None
            )
            wanted = obj["parent"].replace(" ", "_") if obj["parent"] else None
            obj.update(
                piece=idx,
                iou=round(float(weights[a, b]), 4),
                status="matched" if wanted == parent else "parent_mismatch",
            )
    return report


def audit(archive, sample="scene_notes35"):
    notes = json.loads((ROOT / f"run/shared_vocab/{sample}.json").read_bytes())
    out = {}
    with ZipFile(archive) as z:
        for uid, rows in notes.items():
            pieces = json.loads(z.read(f"{uid}/latent.json"))["structure"].get(
                "pieces", []
            )
            trace = json.loads(z.read(f"{uid}/rules.json"))
            out[uid] = compare(pieces, trace, rows)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--sample",
        choices=["scene_notes35", "omissions24", "wing_review"],
        default="scene_notes35",
    )
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.archive, args.sample), indent=2) + "\n")
