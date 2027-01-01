"""Ablate the shading assumption while retaining the flank, ground and foot checks."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv

from . import flock_shape
from .coverage_study import rate
from .generalize_study import image
from .label_targets import inventory
from .structural_study import references


def silhouette(patch):
    """Find a bottom edge of either polarity. Do not require a shading ramp."""
    mid = patch[:, 16:29]
    above = mid[2:5].mean(0)
    back = mid[7:10].mean(0)
    edge = abs(back - above)
    if edge.mean() <= 40 or edge.min() <= 10:
        return
    strength = abs((mid[18:31] - mid[14:27]).clip(-55, 55).mean(1))
    b = 16 + int(strength.argmax())
    if not 17 <= b <= 27 or strength.max() < 15:
        return
    crown = patch[6:11]
    center = crown[:, 12:33].mean()
    if (
        min(abs(center - end.mean()) for end in [crown[:, 5:10], crown[:, -10:-5]])
        <= 12
    ):
        return
    return b, float(strength.max() / 55)


def compare(frames, refs):
    results = {}
    for uid, g in frames:
        families = list(flock_shape.propose(g, flank_check=silhouette))
        if not families:
            continue
        rows = []
        for _, parts in families:
            index = len(rows)
            for j, (role, q) in enumerate(parts):
                part = {"role": role}
                if j:
                    part["parent"] = index
                rows.append((part, q, "silhouette"))
        results[uid] = rate(rows, g.shape[::-1], refs[str(uid)], {"sheep": 20})[
            "detections"
        ]
    counts = Counter()
    for detections in results.values():
        for p in detections:
            counts["predictions"] += 1
            for kind in ("box", "mask"):
                counts[kind + "_hits"] += int(kind in p)
    return {"counts": counts, "photos": results}


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    groups, _ = inventory()
    ids = [i for group in groups.values() for i in group]
    refs = references(args.archive, set(ids), categories=[20])
    frames = ((i, cv.cvtColor(image(i, i > 87207), cv.COLOR_RGB2GRAY)) for i in ids)
    result = compare(frames, refs)
    (args.audit / "flank.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["counts"])
