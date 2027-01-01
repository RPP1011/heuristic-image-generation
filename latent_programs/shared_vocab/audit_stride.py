"""Compare the lower boundary with independent estimates at matched heads.

The selected frames include improved and failed poses. Review coordinates
are in the 160-pixel working frame. Inference never loads this module.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .audit_profiles import match
from .profile_shape import HERE


def survey(archive, review):
    results = []
    count = 0
    with ZipFile(archive) as source:
        for uid, estimates in review.items():
            latent = json.loads(source.read(f"{uid}/latent.json"))
            trace = json.loads(source.read(f"{uid}/rules.json"))
            rows = list(
                zip(latent["structure"].get("pieces", []), trace["pieces"], strict=True)
            )
            heads = [
                (p, np.asarray(t["polygon"]), k)
                for k, (p, t) in enumerate(rows)
                if p.get("role") == "person_head" and "parent" in p
            ]
            count += len(heads)
            pairs, _ = match(heads, [r[:3] for r in estimates])
            for a, b in pairs:
                head, _, k = heads[a]
                owner = head["parent"]
                shapes = [
                    (p, np.asarray(t["polygon"]))
                    for j, (p, t) in enumerate(rows)
                    if j == owner or p.get("parent") == owner
                ]
                bottom = max(q[:, 1].max() for _, q in shapes)
                legs = sum(p.get("role") == "leg" for p, _ in shapes)
                _, _, diameter, low, visible = estimates[b]
                results.append(
                    {
                        "photo": int(uid),
                        "mark": int(b),
                        "head": k,
                        "legs": legs,
                        "visible_legs": visible,
                        "bottom": float(bottom),
                        "error_in_head_widths": round(
                            float(abs(bottom - low) / diameter), 4
                        ),
                    }
                )
    return {
        "photos": len(review),
        "marks": sum(map(len, review.values())),
        "proposed_heads": count,
        "matches": results,
    }


def audit(before, after):
    review = json.loads((HERE / "stride_review.json").read_bytes())
    tests = [survey(p / "automatic.zip", review) for p in (before, after)]
    old, new = [{(r["photo"], r["mark"]): r for r in s["matches"]} for s in tests]
    changed = sorted(
        k
        for k in old.keys() & new.keys()
        if abs(old[k]["bottom"] - new[k]["bottom"]) > 0.1
    )
    errors = [[r[k]["error_in_head_widths"] for k in changed] for r in (old, new)]
    gains = sum(a > b for a, b in zip(*errors, strict=True))
    return {
        "earlier": tests[0],
        "current": tests[1],
        "changed": len(changed),
        "improved": gains,
        "worse": sum(a < b for a, b in zip(*errors, strict=True)),
        "median_errors": [float(np.median(row)) if row else None for row in errors],
        "new_leg_pairs": [
            new[k] for k in changed if old[k]["legs"] == 0 and new[k]["legs"] == 2
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.before, args.after), indent=2))
