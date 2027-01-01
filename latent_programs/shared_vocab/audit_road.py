"""Score small parts on two independent sets of unmarked photos.

Reviewers estimated extents using a ruler. Compare axis-aligned boxes, with
each observation and each label available at most once per scoring pass.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .profile_shape import HERE
from .replay_labels import project
from .structural_study import assignment, box_iou

FAMILIES = {
    "displays": (("display", "tv"), ("display", "laptop")),
    "details": (("wheel", "bicycle"), ("cup_rim", "cup"), ("cup_handle", "cup")),
}


def check_parts(rows, notes, family):
    """Require an immediate parent of the surveyed type, also on negative controls."""
    child, parent = family
    predicted = {}
    for k, (part, polygon, _) in enumerate(rows):
        if part.get("role") != child or "parent" not in part:
            continue
        if rows[part["parent"]][0].get("role") != parent:
            continue
        p = np.asarray(polygon)
        predicted[k] = np.r_[p.min(0), p.max(0)]
    expected = {
        j: np.asarray(box)
        for j, (role, owner, box) in enumerate(notes)
        if (role, owner) == family
    }
    scores = np.zeros((len(predicted), len(expected)))
    for a, x in enumerate(predicted.values()):
        for b, y in enumerate(expected.values()):
            scores[a, b] = box_iou(x, y)
    matches = assignment(scores)
    pairs = [
        [list(predicted)[i], list(expected)[j], round(float(scores[i, j]), 4)]
        for i, j in matches
    ]
    return {
        "reviewed": len(expected),
        "predicted": len(predicted),
        "hits": len(matches),
    }, pairs


def audit(archive):
    reviews = json.loads((HERE / "road_parts.json").read_bytes())
    counts = defaultdict(Counter)
    photos = {}
    with ZipFile(archive) as z:
        for deck, by_id in reviews.items():
            photos[deck] = {}
            for uid, notes in by_id.items():
                scene = json.loads(z.read(uid + "/latent.json"))
                rules = json.loads(z.read(uid + "/rules.json"))
                replayed = project(scene, rules["size"])
                measured = [
                    (p, r["polygon"], r["rule"])
                    for (p, _, _), r in zip(replayed, rules["pieces"], strict=True)
                ]
                data = {}
                for family in FAMILIES[deck]:
                    key = "/".join(reversed(family))
                    values, pairs = check_parts(measured, notes, family)
                    replay, other = check_parts(replayed, notes, family)
                    values["integer_hits"] = replay["hits"]
                    counts[key].update(values)
                    data[key] = dict(**values, pairs=pairs, integer_pairs=other)
                photos[deck][uid] = data
    return {"counts": dict(counts), "photos": photos}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    result = audit(args.folder / "automatic.zip")
    (args.folder / "road_parts.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["counts"])
