"""Rerun the shipping shape paths on the 400 confirmation photos.

Reflect the geometry back into the source coordinates before computing IoU.
For each transform report how many originally successful photos remain successful.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .generalize_study import image, measurements, splits
from .room_rules import Pieces
from .silhouettes import detect
from .structural_study import CLASSES, compare, references, summarize


def infer(uid):
    cv2.setNumThreads(1)
    gray = cv2.cvtColor(image(uid, True), cv2.COLOR_RGB2GRAY)
    cases = {}
    for tag, view in (
        ("original", gray),
        ("inverted", 255 - gray),
        ("mirrored", gray[:, ::-1]),
    ):
        items = Pieces(np.array(view.shape[1::-1]) * 4)
        detect(view, items)
        if tag == "mirrored":
            for _, q, _ in items.rows:
                q[:, 0] = items.size[0] - q[:, 0]
        cases[tag] = measurements(gray.shape, items.rows)
    return uid, cases


def evaluate(results, refs):
    scores = {}
    for uid, cases in results.items():
        for tag, source in cases.items():
            row = {name: compare(source, refs[str(uid)], name) for name in CLASSES}
            row["labels"] = [p["role"] for p in source["pieces"]]
            scores.setdefault(tag, {})[uid] = row
    report = {}
    for tag, rows in scores.items():
        summary = summarize(list(rows.values()))
        for name in CLASSES:
            for metric in ("box_hits", "mask_hits"):
                key = f"retained_images_with_{metric}"
                summary[name][key] = sum(
                    bool(row[name][metric] and scores["original"][uid][name][metric])
                    for uid, row in rows.items()
                )
        report[tag] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    ids = splits()[0]["confirmation"]
    with Pool(args.jobs) as pool:
        results = dict(pool.imap(infer, ids))
    report = evaluate(results, references(args.archive, set(ids)))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
