"""Separate proposal shortages from placement errors in a saved object audit.

The bound holds each photograph's predicted class counts fixed. It grants
perfect positions, outlines and visibility. No references reach inference.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .accuracy import matched_ids


def verify_matches(detections, expected):
    for metric in ("box", "mask"):
        used = set()
        for d in detections:
            if metric not in d:
                continue
            k = str(d[metric])
            if k in used or expected.get(k) != d["role"] or d[metric + "_iou"] < 0.5:
                raise ValueError(f"Invalid {metric} assignment for {k}")
            used.add(k)


def count_bounds(records):
    """Exclusive miss categories. Surplus predictions cannot offset another shortage."""
    seen = {d["role"] for r in records for d in r["after"]["detections"]}
    totals = defaultdict(Counter)
    for r in records:
        truth = r["expected"]
        inst = Counter(truth.values())
        preds = r["after"]["detections"]
        verify_matches(preds, truth)
        offered = Counter(d["role"] for d in preds)
        hits = Counter(truth[k] for k in matched_ids(preds, "box_and_mask"))
        for role in offered.keys() | inst.keys():
            n, m, k = inst[role], offered[role], hits[role]
            available = min(n, m)
            row = {
                "targets": n,
                "predicted": m,
                "matches": k,
                "label_count_ceiling": available,
                "unseen_class": n if role not in seen else 0,
                "no_prediction_here": n if role in seen and not m else 0,
                "too_few": max(n - m, 0) if m else 0,
                "placement_or_assignment": available - k,
                "excess": m - available,
            }
            totals[role].update(row)
            totals["all"].update(row)
    return totals


def band(length):
    for x in (8, 16, 32, 64):
        if length < x:
            return f"under_{x}" if x == 8 else f"{x // 2}_to_under_{x}"
    return "64_or_more"


def by_size(records, refs):
    """Count recall by the shorter side of each truth box at 160px long side."""
    if {str(r["id"]) for r in records} != refs.keys():
        raise ValueError("Audit and reference inventories differ")
    seen = {d["role"] for r in records for d in r["after"]["detections"]}
    totals = defaultdict(Counter)
    for r in records:
        ref = refs[str(r["id"])]
        scale = 160 / max(ref["size"])
        boxes = {str(i["id"]): i["bbox"] for i in ref["categories"] if not i["iscrowd"]}
        truth = r["expected"]
        if boxes.keys() != truth.keys():
            raise ValueError(f"Object inventory differs in photo {r['id']}")
        count = Counter(truth.values())
        hits = matched_ids(r["after"]["detections"], "box_and_mask")
        for idx, role in truth.items():
            size = band(scale * min(boxes[idx][2:]))
            for key in (
                "all",
                role,
                "single" if count[role] == 1 else "repeated",
                "covered" if role in seen else "unseen",
            ):
                for extent in ("all", size):
                    totals[key, extent].update(targets=1, joint=int(idx in hits))
    return totals


def write(folder, reference_path=None):
    records = list(map(json.loads, (folder / "errors.jsonl").read_text().splitlines()))
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Expected one audit row per photo")
    totals = count_bounds(records)
    with (folder / "counts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", *totals["all"]])
        for key, c in sorted(
            totals.items(), key=lambda row: (-row[1]["targets"], row[0])
        ):
            writer.writerow([key, *[c[t] for t in totals["all"]]])
    if reference_path:
        groups = by_size(records, json.loads(reference_path.read_bytes()))
        with (folder / "size.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "group_or_class",
                    "shorter_box_side_at_160",
                    "targets",
                    "joint_hits",
                    "recall_percent",
                ]
            )
            for key, c in sorted(groups.items()):
                writer.writerow(
                    [
                        *key,
                        c["targets"],
                        c["joint"],
                        round(100 * c["joint"] / c["targets"], 3),
                    ]
                )
    return totals["all"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Audit directory with errors.jsonl")
    parser.add_argument(
        "--references", type=Path, help="Optional inventory for size.csv"
    )
    args = parser.parse_args()
    print(json.dumps(write(args.folder, args.references), indent=2))
