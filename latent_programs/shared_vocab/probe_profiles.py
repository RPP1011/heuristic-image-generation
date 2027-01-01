"""Evaluation only. Locate missed heads and replay body construction at review centers.

A corrected center is a diagnostic intervention. Neither its geometry nor the
automatic comparison is written to the latent or fed back into detection.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import profile_shape
from .audit_profiles import check, match
from .coverage_study import rate
from .generalize_study import image
from .label_targets import inventory


def forced(gray, notes):
    rows, details = [], []
    for note in notes:
        shapes, shoulders, sides, support, _ = profile_shape.fit_body(gray, *note)
        stats = {
            "shoulders": round(float(shoulders), 4),
            "flanks": sides.round(4).tolist(),
            "stance": round(float(support), 4),
        }
        parent = len(rows)
        for n, (role, q) in enumerate(shapes):
            p = {"role": role}
            if n:
                p["parent"] = parent
            rows.append((p, q, "review probe"))
        details.append({"head": note, "piece": parent, **stats})
    return rows, details


def stages(gray, notes, missed):
    """At each stage ask which notes still have a close, similarly sized peak."""
    a, b = profile_shape.tables()
    raw = profile_shape.candidates(gray, b + 0.35 * a, minimum=3.0, limit=None)
    gated = list(profile_shape.proposals(gray, include_marginal=True))
    fitted = list(profile_shape.propose(gray))

    def peaks(rows):
        for i, (_, x, y, d, _) in enumerate(rows):
            yield (
                i,
                np.array([[x - 0.51 * d, y - 0.61 * d], [x + 0.51 * d, y + 0.61 * d]]),
                True,
            )

    checks = [
        ("no_near_peak", list(peaks(raw))),
        ("score", list(peaks(gated))),
        (
            "body_or_agreement",
            [(i, q[1][1], True) for i, (_, q, _) in enumerate(fitted)],
        ),
    ]
    outcomes = {}
    for label, candidates in checks:
        paired = {j for _, j in match(candidates, notes)[0]}
        for j in missed:
            if j not in paired:
                outcomes.setdefault(j, label)
    for j in missed:
        outcomes.setdefault(j, "later_competition_or_assignment")
    return outcomes


def replay(folder, references):
    groups, _ = inventory()
    extra = set(groups["additional"] + groups["confirmation"] + groups["extension"])
    notes = json.loads((profile_shape.HERE / "angle_review.json").read_bytes())
    review = check(folder / "automatic.zip", "angle_review.json")["photos"]
    # Additional manual control on one development miss, apart from the review.
    extra_control = json.loads((profile_shape.HERE / "head_controls.json").read_bytes())
    assert not notes.keys() & extra_control.keys()
    totals, reasons = Counter(), Counter()
    records = {}
    for uid, heads in (notes | extra_control).items():
        gray = cv2.cvtColor(image(int(uid), int(uid) in extra), cv2.COLOR_RGB2GRAY)
        missed = review.get(uid, {}).get("missed_heads", list(range(len(heads))))
        why = stages(gray, heads, missed) if missed else {}
        rows, details = forced(gray, heads)
        scored = rate(rows, list(gray.shape[1::-1]), references[uid], {"person": 1})
        for n, (stats, r) in enumerate(zip(details, scored["detections"], strict=True)):
            stats["first_absent"] = why.get(n)
            stats["body_test"] = r
            if uid not in extra_control:
                totals.update(heads=1, box=int("box" in r), mask=int("mask" in r))
                if n in missed:
                    reasons[why[n]] += 1
                    totals.update(
                        missed=1,
                        missed_box=int("box" in r),
                        missed_mask=int("mask" in r),
                    )
        records[uid] = details
    return {
        "review_only": dict(totals),
        "first_absent": dict(reasons),
        "separate_manual_control": list(extra_control),
        "photos": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "references",
        type=Path,
        help="evaluation instance JSON from the inventory study",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = replay(args.folder, json.loads(args.references.read_bytes()))
    print(
        result["review_only"],
        result["first_absent"],
        {i: result["photos"][i] for i in result["separate_manual_control"]},
    )
    (args.folder / "body_probes.json").write_text(json.dumps(result, indent=2) + "\n")
