"""Score anonymous photo reviews on head boxes and visible attachment points.

The set includes every initial positive plus selected controls. It can test
placement given acceptance. It cannot estimate recall on unreviewed photos.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .catalog import ROOT
from .structural_study import assignment, box_iou


def head_groups(pieces, rules):
    """Collect all head descendants. Ear vertex zero is the measured tip."""
    groups = {}
    owners = {}
    for i, (piece, m) in enumerate(zip(pieces, rules, strict=True)):
        name = piece.get("role")
        if name == "cat_head":
            groups[i] = {"head": [], "ear": [], "eye": []}
            owners[i] = i
        elif piece.get("parent") in owners:
            owners[i] = owners[piece["parent"]]
        if i not in owners:
            continue
        q = np.asarray(m["polygon"])
        candidate = groups[owners[i]]
        candidate["head"].append(q)
        if name == "ear":
            candidate["ear"].append(q[0])
        elif name in ("eye", "closed_eye"):
            candidate["eye"].append(q.mean(axis=0))
    for key, group in groups.items():
        points = np.vstack(group["head"])
        landmarks = []
        for name in ["ear", "eye"]:
            parts = sorted(group[name], key=lambda p: p[0])
            landmarks.extend(parts if len(parts) == 2 else [None, None])
        yield key, np.r_[points.min(0), points.max(0)], landmarks


def check(archive):
    records = ROOT / "run/shared_vocab"
    review = json.loads((records / "cat_review.json").read_bytes())
    fitting = json.loads((records / "cat_landmarks.json").read_bytes())
    result = {}
    counts = {k: Counter() for k in ["all", "landmarks", "other"]}
    with ZipFile(archive) as z:
        predicted = set()
        for name in z.namelist():
            if not name.endswith("/latent.json"):
                continue
            uid = name.split("/")[0]
            pieces = json.loads(z.read(name))["structure"].get("pieces", [])
            if any(p.get("role") == "cat_head" for p in pieces):
                predicted.add(uid)
            if uid not in review:
                continue
            notes = review[uid]
            groups = list(
                head_groups(pieces, json.loads(z.read(f"{uid}/rules.json"))["pieces"])
            )
            overlap = np.zeros((len(groups), len(notes)))
            for j, (_, box, _) in enumerate(groups):
                for k, note in enumerate(notes):
                    overlap[j, k] = box_iou(box, np.asarray(note["box"]))
            hits = assignment(overlap)
            subset = "landmarks" if uid in fitting else "other"
            case = Counter(
                photos=1,
                reviewed_heads=len(notes),
                predicted_heads=len(groups),
                head_hits=len(hits),
            )
            details = []
            for j, k in hits:
                number, _, points = groups[j]
                x, _, right, _ = notes[k]["box"]
                width = max(1, right - x)
                errors = []
                for p, (expected, detected) in enumerate(
                    zip(notes[k]["points"], points, strict=True)
                ):
                    role = "ear" if p < 2 else "eye"
                    if expected is None:
                        errors.append(None)
                        continue
                    case[role + "_visible"] += 1
                    if detected is None:
                        errors.append("missing")
                        continue
                    error = np.linalg.norm(np.asarray(expected) - detected) / width
                    errors.append(round(float(error), 4))
                    case[role + "_within_tenth"] += int(error <= 0.1)
                details.append(
                    {
                        "piece": number,
                        "target": k,
                        "iou": round(float(overlap[j, k]), 4),
                        "relative_errors": errors,
                    }
                )
            result[uid] = {"subset": subset, "counts": dict(case), "matches": details}
            counts[subset].update(case)
            counts["all"].update(case)
    return {
        "counts": counts,
        "photos": result,
        "unreviewed_predictions": sorted(predicted - review.keys()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    report = check(out / "automatic.zip")
    print(report["counts"])
    (out / "heads.json").write_text(json.dumps(report, indent=2) + "\n")
