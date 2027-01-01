"""Check top-connected sky outlines against independent, coarse column marks."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from .sky_cells import HERE


def reference(shape, mark):
    """Interpret ten estimates as vertical strips, including thin horizon gaps."""
    if len(mark) != 10 or set(mark) - set("0123456789ah"):
        raise ValueError("Need ten top-down estimates")
    depth = np.array([0.04 if c == "h" else int(c, 16) / 10 for c in mark])
    h, w = shape
    x = np.floor(10 * (np.arange(w) + 0.5) / w).astype(int)
    return (np.arange(h)[:, None] + 0.5) < depth[x] * h


def mask(shape, poly):
    q = np.rint((np.asarray(poly) - 0.5) * 256).astype("i4")
    return cv.fillPoly(np.zeros(shape, "u1"), [q], 1, shift=8).astype(bool)


def overlap(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def check(path):
    review = json.loads((HERE / "sky_review.json").read_bytes())
    fitting = json.loads((HERE / "sky_marks.json").read_bytes())
    photos = {}
    totals = {}
    with ZipFile(path) as z:
        for uid, mark in review.items():
            parts = json.loads(z.read(f"{uid}/latent.json"))["structure"].get(
                "pieces", []
            )
            record = json.loads(z.read(f"{uid}/rules.json"))
            shape = tuple(record["size"][::-1])
            actual = reference(shape, mark)
            sky = [
                (p, r)
                for p, r in zip(parts, record["pieces"], strict=True)
                if p.get("role") == "sky"
            ]
            stats = {"outside_fit": uid not in fitting, "marked": bool(actual.any())}
            if sky:
                [(p, r)] = sky
                shape_iou = overlap(mask(shape, r["polygon"]), actual)
                size = np.array(record["size"])
                view = np.rint(size * 256 / max(size))
                xy = (
                    (np.array(p["outline"]).reshape(-1, 2) - (256 - view) / 2)
                    * size
                    / view
                )
                replay_iou = overlap(mask(shape, xy), actual)
                stats.update(
                    rule=r["rule"],
                    iou=round(float(shape_iou), 4),
                    replay_iou=round(float(replay_iou), 4),
                )
            group = stats.get("rule", "controls")
            photos[uid] = stats
            for key in [group, "all"] + (
                ["outside_fit/" + group] if stats["outside_fit"] else []
            ):
                counts = totals.setdefault(key, Counter())
                counts["photos"] += 1
                counts["marked"] += int(stats["marked"])
                if sky:
                    counts["proposed"] += 1
                    counts["matches"] += int(shape_iou >= 0.50)
                    counts["replay_matches"] += int(replay_iou >= 0.50)
    return {"counts": totals, "photos": photos}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit", type=Path)
    args = cli.parse_args()
    result = check(args.audit / "automatic.zip")
    (args.audit / "sky.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counts"], indent=2))
