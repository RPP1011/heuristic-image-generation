"""Test the representation separately from perception on the same input frame.

For each evaluation reference keep the original identity fixed. Compare a
single simplified piece to its target, then let later pieces occlude it and
include its children. Also score the automatic latent after quantization.
Neither corrected geometry nor reference names go through the detector.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .coverage_study import rate
from .label_targets import categories, inventory
from .review_parts import mask
from .structural_study import box_iou, rectangle, reference_masks, references


def project(scene, size):
    """Undo the aspect-preserving scene transform, keeping quantization error."""
    size = np.asarray(size)
    view = np.maximum(1, np.rint(size * 256 / max(size)))
    rows = []
    for part in scene["structure"].get("pieces", []):
        coords = np.array(part["outline"]).reshape(-1, 2)
        xy = (coords - (256 - view) / 2) * size / view
        rows.append((part, xy, "replayed"))
    return rows


def corrected(scene, links, size, ref, classes):
    rows = project(scene, size)
    owners = np.zeros(size[::-1], np.int32)
    roots = []
    families = defaultdict(list)
    for j, ((part, q, _), link) in enumerate(zip(rows, links, strict=True)):
        parent = part.get("parent")
        root = roots[parent] if parent is not None else j
        roots.append(root)
        families[root].append(j)
        cv2.fillPoly(owners, [np.rint((q - 0.5) * 256).astype("i4")], j + 1, shift=8)
    targets = {}
    by_class = defaultdict(list)
    for obj in ref["categories"]:
        if not obj["iscrowd"]:
            by_class[obj["category_id"]].append(obj["id"])
    for cid, ids in by_class.items():
        for uid, (box, support, _) in zip(
            ids, reference_masks(ref, size[::-1], cid), strict=True
        ):
            targets[uid] = (classes[cid], box, support)
    for j, link in enumerate(links):
        if link["source"] != "coco" or link["shape"] == "crowd_extent":
            continue
        role, box, support = targets.pop(link["id"])
        part, q, _ = rows[j]
        if role != part["role"]:
            raise ValueError("Reference label and identity disagree")
        own = mask(size, q)
        visible = owners == j + 1
        for child in families[j][1:]:
            visible |= owners == child + 1
        row = {
            "id": link["id"],
            "role": role,
            "shape": link["shape"],
            "empty_target": not support.any(),
        }
        for name, estimate in [("alone", own), ("visible", visible)]:
            row[name + "_box"] = bool(box_iou(rectangle(estimate), box) >= 0.5)
            row[name + "_mask"] = bool(
                (support & estimate).sum() / max(1, (support | estimate).sum()) >= 0.5
            )
        yield row
    if targets:
        raise ValueError("Some references are missing")


def replay(out, refs, classes):
    totals = defaultdict(Counter)
    category = {v: k for k, v in classes.items()}
    with (
        ZipFile(out / "references.zip") as truth,
        ZipFile(out / "automatic.zip") as predicted,
        (out / "replay_errors.jsonl").open("w") as ledger,
    ):
        for uid, ref in refs.items():
            size = json.loads(predicted.read(f"{uid}/rules.json"))["size"]
            scene = json.loads(truth.read(f"{uid}/latent.json"))
            links = json.loads(truth.read(f"{uid}/origins.json"))["links"]
            failures = []
            for r in corrected(scene, links, size, ref, classes):
                for key in ("all", r["shape"]):
                    counts = totals[key]
                    counts["instances"] += 1
                    for k in (
                        "empty_target",
                        "alone_box",
                        "alone_mask",
                        "visible_box",
                        "visible_mask",
                    ):
                        counts[k] += int(r[k])
                    for metric in ("box", "mask"):
                        counts["lost_" + metric] += int(
                            r["alone_" + metric] and not r["visible_" + metric]
                        )
                        counts["gained_" + metric] += int(
                            not r["alone_" + metric] and r["visible_" + metric]
                        )
                if not (r["visible_box"] and r["visible_mask"]):
                    failures.append(r)
            auto = json.loads(predicted.read(f"{uid}/latent.json"))
            scores = rate(project(auto, size), size, ref, category)["detections"]
            tally = totals["automatic_quantized"]
            tally["predictions"] += len(scores)
            for k in ("box", "mask"):
                tally[k + "_hits"] += sum(k in d for d in scores)
            ledger.write(
                json.dumps(
                    {
                        "id": int(uid),
                        "corrected_failures": failures,
                        "automatic_quantized": scores,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
    (out / "replay.json").write_text(json.dumps(totals, indent=2) + "\n")
    return dict(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    groups, _ = inventory()
    labels = categories(args.archive)
    refs = references(
        args.archive, {i for ids in groups.values() for i in ids}, categories=labels
    )
    print(replay(args.out, refs, labels))
