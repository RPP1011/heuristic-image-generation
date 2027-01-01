"""Measure incremental bed detection and an equal-box rectangular control.

The previous and current archives contain only automatic geometry. The
annotation file enters solely in the pair of calls to the inventory scorer.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .accuracy import matched_ids
from .coverage_study import rate
from .profile_shape import HERE


def read(z, uid):
    parts = json.loads(z.read(f"{uid}/latent.json"))["structure"].get("pieces", [])
    trace = json.loads(z.read(f"{uid}/rules.json"))
    return np.asarray(trace["size"]), [
        (part, np.asarray(evidence["polygon"]), evidence["rule"])
        for part, evidence in zip(parts, trace["pieces"], strict=True)
    ]


def compare(rows, size, ref):
    """Fix the class, layer and extent. Replace the new contour with a rectangle."""
    (idx,) = [i for i, (part, _, _) in enumerate(rows) if part.get("role") == "bed"]
    part, q, t = rows[idx]
    l, top = q.min(0)
    r, b = q.max(0)
    alternative = rows.copy()
    alternative[idx] = (part, np.asarray([[l, top], [r, top], [r, b], [l, b]]), t)

    def evaluate(items):
        (d,) = rate(items, size, ref, {"bed": 65})["detections"]
        return d

    return evaluate(rows), evaluate(alternative)


def audit(before, current, annotations):
    fitting = set(json.loads((HERE / "span_marks.json").read_bytes())["ids"])
    totals = {key: Counter() for key in ("all", "fit", "outside")}
    changed = {}
    refs = json.loads(annotations.read_bytes())
    with ZipFile(before) as previous, ZipFile(current) as z:
        for uid, ref in refs.items():
            size, prior = read(previous, uid)
            view, rows = read(z, uid)
            if not np.array_equal(size, view):
                raise ValueError(uid)
            cnt = Counter(
                photos=1,
                targets=sum(
                    v["category_id"] == 65 and not v["iscrowd"]
                    for v in ref["categories"]
                ),
            )

            def beds(items):
                return [q for part, q, _ in items if part.get("role") == "bed"]

            old, new = beds(prior), beds(rows)
            if len(old) == len(new):
                np.testing.assert_array_equal(old, new)
            else:
                if old or len(new) != 1:
                    raise ValueError(uid)
                detected, control = compare(rows, size, ref)
                cnt["introduced"] = 1
                for key in ("box", "mask", "box_and_mask"):
                    cnt[key] = len(matched_ids([detected], key))
                cnt["rectangular_control"] = len(matched_ids([control], "box_and_mask"))
                changed[uid] = {"automatic": detected, "rectangle": control}
            totals["all"].update(cnt)
            totals["fit" if int(uid) in fitting else "outside"].update(cnt)
    return {"counts": totals, "details": changed}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "current", "annotations", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    report = audit(args.previous, args.current, args.annotations)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["counts"])
