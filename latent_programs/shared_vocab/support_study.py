"""Test seat supports in isolation, including unmatched proposals on negatives."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .generalize_study import image, measurements, splits
from .room_rules import Pieces
from .seat_support import propose
from .shape_search import append
from .structural_study import compare, references, tally


def infer(task):
    uid, fresh = task
    cv2.setNumThreads(1)
    gray = cv2.cvtColor(image(uid, fresh), cv2.COLOR_RGB2GRAY)
    items = Pieces(np.array(gray.shape[1::-1]) * 4)
    append(items, 4, "paired supports and upper rail", propose(gray))
    return uid, measurements(gray.shape, items.rows)


def evaluate(results, refs):
    report = {}
    for name, ids in splits()[0].items():
        rows = [
            {"id": uid, "chair": compare(results[uid], refs[str(uid)], "chair")}
            for uid in ids
        ]
        report[name] = {
            "images": len(ids),
            **tally(rows, "chair"),
            "proposed": [row for row in rows if row["chair"]["proposals"]],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    tasks = [
        (uid, name in ("additional", "confirmation"))
        for name, ids in splits()[0].items()
        for uid in ids
    ]
    with Pool(args.jobs) as pool:
        results = dict(pool.imap(infer, tasks))
    report = evaluate(results, references(args.archive, set(results)))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
