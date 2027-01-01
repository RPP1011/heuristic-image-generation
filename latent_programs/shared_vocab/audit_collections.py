"""One-to-one scoring of explicit groups, including proposals outside crowd photos."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .crowd_review import decode
from .generalize_study import measurements
from .label_targets import categories, inventory
from .replay_labels import project
from .structural_study import assignment, box_iou, predicted, rectangle, references


def reference(ann, size):
    """Use decoded support for both the tight box and visible area."""
    full = decode(ann["segmentation"])
    scale = np.array(size) / full.shape[::-1]
    bounds = rectangle(full)
    extent = np.prod(bounds[2:] - bounds[:2])
    coverage = cv2.resize(full.astype("f"), tuple(size), interpolation=cv2.INTER_AREA)
    return {
        "annotation": ann["id"],
        "mask": coverage,
        "box": bounds * np.tile(scale, 2),
        "fill": float(full.sum() / max(1, extent)),
    }


def match(masks, targets):
    """A single predicted collection can explain at most one same-class mask."""
    box = np.zeros((len(masks), len(targets)))
    iou = np.zeros_like(box)
    for j, (_, mask) in enumerate(masks):
        for k, target in enumerate(targets):
            support = target["mask"]
            inter = float(support[mask].sum())
            union = float(support.sum()) + int(mask.sum()) - inter
            iou[j, k] = inter / max(1e-8, union)
            box[j, k] = box_iou(rectangle(mask), target["box"])
    rows = [{"piece": j, "visible_pixels": int(m.sum())} for j, m in masks]
    for name, scores in [("box", box), ("mask", iou)]:
        for j, k in assignment(scores):
            rows[j][name] = targets[k]["annotation"]
            rows[j][name + "_iou"] = round(float(scores[j, k]), 5)
        for j, row in enumerate(rows):
            row["best_" + name] = round(float(scores[j].max(initial=0)), 5)
    return rows


def evaluate(scene, trace, groups, classes):
    size = trace["size"]
    parts = scene["structure"].get("pieces", [])
    targets = {}
    for ann in groups:
        role = classes[ann["category_id"]]
        targets.setdefault(role, []).append(reference(ann, size))
    indices = {}
    for j, p in enumerate(parts):
        role = p.get("role", "")
        if role.endswith("_group"):
            indices.setdefault(role[:-6], []).append(j)
    if not targets and not indices:
        return {}
    result = {
        role: {
            "targets": [
                {"annotation": t["annotation"], "fill": round(t["fill"], 5)}
                for t in targets.get(role, [])
            ]
        }
        for role in sorted(set(indices) | set(targets))
    }
    raw = [
        (p, np.array(q["polygon"]), q["rule"])
        for p, q in zip(parts, trace["pieces"], strict=True)
    ]
    for mode, rows in [("measured", raw), ("replayed", project(scene, size))]:
        if indices:
            scale = np.rint(np.asarray(size) * 640 / max(size)) / size
            measured = measurements(
                size[::-1], [(p, scale * q, {"rule": rule}) for p, q, rule in rows]
            )
        for role, record in result.items():
            masks = []
            if role in indices:
                detections = predicted(measured, role + "_group")
                masks = [
                    (j, m) for j, (m, _) in zip(indices[role], detections, strict=True)
                ]
            record[mode] = match(masks, targets.get(role, []))
    return result


def audit(out, refs, classes):
    totals = Counter()
    labels = {}
    photos = {}
    with ZipFile(out / "automatic.zip") as z:
        for uid, ref in refs.items():
            groups = [ann for ann in ref["categories"] if ann["iscrowd"]]
            scene = json.loads(z.read(f"{uid}/latent.json"))
            if not groups and not any(
                p.get("role", "").endswith("_group")
                for p in scene["structure"].get("pieces", [])
            ):
                continue
            report = evaluate(
                scene, json.loads(z.read(f"{uid}/rules.json")), groups, classes
            )
            photos[uid] = report
            for role, r in report.items():
                counts = Counter(
                    groups=len(r["targets"]),
                    proposals=len(r["measured"]),
                    sparse=sum(t["fill"] < 0.5 for t in r["targets"]),
                )
                for mode in ("measured", "replayed"):
                    for name in ("box", "mask"):
                        counts[mode + "_" + name] = sum(name in row for row in r[mode])
                labels.setdefault(role, Counter()).update(counts)
                totals.update(counts)
    out.joinpath("collections.json").write_text(
        json.dumps({"summary": totals, "roles": labels, "photos": photos}, indent=2)
        + "\n"
    )
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    labels = categories(args.archive)
    ids = set().union(*inventory()[0].values())
    print(audit(args.out, references(args.archive, ids, categories=labels), labels))
