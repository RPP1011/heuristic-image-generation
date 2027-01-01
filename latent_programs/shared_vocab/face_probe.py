"""Negative control for reuse of directional votes on cat faces.

Report center containment in whole-cat annotations. This is a weak upper
bound on face localization, since even a center on a tail can pass.
This experiment has no path into inference.
"""

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .catalog import ROOT
from .directional import GRID, peaks
from .generalize_study import image, splits
from .measure_directions import difference, measure, mirrored, sample
from .structural_study import references


def groups(*, extra=False):
    split, original = splits()
    check = split["reserved"] + split["additional"] + split["confirmation"]
    cases = {"other_photos": check, "original35": sorted(original)}
    if extra:
        photos = sorted((ROOT / "cache/contours").glob("[0-9]*.jpg"))
        random.Random(9301).shuffle(photos)
        cases["fresh"] = [int(f.stem) for f in photos[1800:]]
    return cases


def gray(uid):
    fresh = not (ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png").exists()
    return cv2.cvtColor(image(uid, fresh), cv2.COLOR_RGB2GRAY)


def fit(local):
    marks = json.loads((ROOT / "run/shared_vocab/marked_cat_faces.json").read_bytes())
    if set(map(int, marks)) & {i for ids in groups(extra=True).values() for i in ids}:
        raise ValueError("Probe landmarks overlap evaluation")
    frames = [
        (gray(int(uid)), [(x, y - 0.04 * w, 0.62 * w) for x, y, w in labels])
        for uid, labels in marks.items()
    ]
    if local:
        support = np.zeros((GRID, GRID, 1), "f")
        support[:8, 2:10] = 1
        weights = measure(frames, minimum=0.7, support=support)
    else:
        weights = measure(frames)
    return tuple(np.rint(w * 512) / 512 for w in weights)


def infer(task):
    uid, local, (repeat, contrast) = task
    cv2.setNumThreads(1)
    candidates = []
    im = gray(uid)
    for raw, x, y, d, field in peaks(im, repeat, minimum=0.7 if local else 1.04):
        score = float((field * (contrast + 0.65 * repeat)).sum())
        width = float(d / 0.62)
        candidates.append(
            [
                round(score, 4),
                round(raw, 4),
                round(float(x), 2),
                round(float(y + 0.04 * width), 2),
                round(width, 2),
            ]
        )
    return uid, sorted(candidates, reverse=True)


def focus(g, x, y, w):
    """More cells across the face, with the eyes near the center of the grid."""
    return sample(g, x, y - 0.25 * w, w * 0.43)


def fine_table(rows):
    marks = json.loads((ROOT / "run/shared_vocab/marked_cat_faces.json").read_bytes())
    pos, neg = [], []
    for uid, labels in marks.items():
        for x, y, w in labels:
            g = gray(int(uid))
            pos.extend(focus(g, x, y, w * k) for k in (0.87, 1, 1.14))
    dev, original = splits()
    for uid in dev["development"]:
        if uid in original or marks.get(str(uid)):
            continue
        g = gray(uid)
        neg.extend(
            focus(g, x, y, w) for score, _, x, y, w in rows[uid][:5] if score > 1.65
        )
    weights = difference(mirrored(pos), mirrored(neg), 0.055, include_positive=True)
    return np.rint(weights * 512) / 512


def choose(rows):
    return next((p for p in rows if p[0] >= 3.50 and p[1] >= 1.30), None)


def verify(g, peak, weights):
    """Score the neighborhood without moving the predicted center used for scoring."""
    _, _, x, y, w = peak
    return max(
        float((focus(g, x + w * i, y + w * j, w * k) * weights).sum())
        for i in (-0.08, 0, 0.08)
        for j in (-0.08, 0, 0.08)
        for k in (0.83, 1, 1.2)
    )


def evaluate(rows, refs, *, extra=False, fine=None):
    report = {}
    for name, ids in groups(extra=extra).items():
        positives = 0
        proposals = []
        for uid in ids:
            ref = refs[str(uid)]
            cats = [
                a
                for a in ref["categories"]
                if a["category_id"] == 17 and not a["iscrowd"]
            ]
            positives += bool(cats)
            peak = choose(rows[uid])
            if peak is None:
                continue
            score, raw, x, y, width = peak
            center = (
                np.array([x, y])
                * ref["size"]
                / np.rint(160 * np.array(ref["size"]) / max(ref["size"]))
            )
            inside = any(
                cv2.pointPolygonTest(
                    np.array(poly, "f").reshape(-1, 2), tuple(center), False
                )
                >= 0
                for a in cats
                for poly in a["segmentation"]
            )
            proposals.append(
                {
                    "id": uid,
                    "score": score,
                    "repeat": raw,
                    "center": [x, y],
                    "width": width,
                    "has_cat": bool(cats),
                    "inside_cat": inside,
                }
            )
        report[name] = {
            "images": len(ids),
            "positive_photos": positives,
            "photos_with_proposal": len(proposals),
            "in_positive_photo": sum(p["has_cat"] for p in proposals),
            "inside_cat": sum(p["inside_cat"] for p in proposals),
            "proposals": proposals,
        }
        if fine is not None:
            for proposal in proposals:
                proposal["detail_score"] = round(float(fine[proposal["id"]]), 6)
            for threshold in (1.80, 1.87):
                kept = [p for p in proposals if fine[p["id"]] >= threshold]
                report[name][f"detail_{threshold:.2f}"] = {
                    "photos_with_proposal": len(kept),
                    "in_positive_photo": sum(p["has_cat"] for p in kept),
                    "inside_cat": sum(p["inside_cat"] for p in kept),
                }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    ids = [uid for values in groups(extra=True).values() for uid in values]
    cv2.setNumThreads(1)
    results = {}
    for local, name in [(False, "full_grid"), (True, "local_grid")]:
        tables = fit(local)
        tasks = ids + splits()[0]["development"] if local else ids
        tasks = sorted(set(tasks))
        with Pool(args.jobs) as pool:
            results[name] = dict(
                pool.imap(infer, [(uid, local, tables) for uid in tasks], chunksize=8)
            )
    local_rows = results["local_grid"]
    weights = fine_table(local_rows)
    scores = {
        uid: verify(gray(uid), peak, weights)
        for uid in ids
        if (peak := choose(local_rows[uid])) is not None
    }
    refs = references(args.archive, set(ids), categories=(17,))
    report = {
        "full_grid": evaluate(results["full_grid"], refs),
        "local_grid": evaluate(local_rows, refs, extra=True, fine=scores),
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
