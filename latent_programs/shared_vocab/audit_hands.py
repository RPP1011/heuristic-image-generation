"""Check measured and replayed pivots and hand directions against a blind review."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .profile_shape import HERE
from .replay_labels import project
from .structural_study import assignment


def directions(points):
    v = np.asarray(points).reshape(-1, 2)
    return np.degrees(np.arctan2(v[:, 1], v[:, 0]))


def direction_matches(predicted, expected, shift=0):
    # The first and last vertices of a hand straddle its pivot.
    delta = directions(predicted)[:, None] + shift - directions(expected)[None, :]
    difference = abs((delta + 180) % 360 - 180)
    strength = np.clip(1 - difference / 30, 0, 1)
    for j, v in enumerate(predicted):
        if np.linalg.norm(v) < 0.5:
            strength[j] = 0
    return [(j, k, round(float(difference[j, k]), 2)) for j, k in assignment(strength)]


def measure(rows, review):
    faces = [
        (j, q.mean(0), np.ptp(q, axis=0).max())
        for j, (p, q, _) in enumerate(rows)
        if p.get("role") == "clock_face"
    ]
    weights = np.zeros((len(faces), len(review)))
    for i, (_, center, d) in enumerate(faces):
        for j, (x, y, _) in enumerate(review):
            error = np.linalg.norm(center - [x, y])
            weights[i, j] = max(0, 1 - error / (2 * max(2, 0.15 * d)))
    counts = Counter(
        photos=1,
        faces=len(faces),
        reviewed_faces=len(review),
        reviewed_hands=sum(len(t) for _, _, t in review),
        hands=sum(p.get("role") == "clock_hand" for p, _, _ in rows),
    )
    pairings = []
    for i, j in assignment(weights):
        parent, center, d = faces[i]
        x, y, tips = review[j]
        vectors = [
            q[1:3].mean(0) - q[[0, 3]].mean(0)
            for p, q, _ in rows
            if p.get("role") == "clock_hand" and p.get("parent") == parent
        ]
        truth = np.array(tips).reshape(-1, 2) - [x, y]
        matched = direction_matches(vectors, truth)
        counts.update(
            pivots=1,
            hands_on_readable_faces=len(vectors) if tips else 0,
            directions=len(matched),
            turned=len(direction_matches(vectors, truth, 90)),
        )
        pairings.append(
            {
                "face": parent,
                "note": j,
                "pivot_error": round(float(np.linalg.norm(center - [x, y])), 2),
                "matches": matched,
            }
        )
    return {"counts": dict(counts), "pairs": pairings}


def check(archive):
    review = json.loads((HERE / "hand_review.json").read_bytes())
    summary = {}
    with ZipFile(archive) as z:
        for mode in ("measured", "replayed"):
            totals = Counter()
            photos = {}
            for uid, notes in review.items():
                scene = json.loads(z.read(f"{uid}/latent.json"))
                rules = json.loads(z.read(f"{uid}/rules.json"))
                rows = project(scene, rules["size"])
                if mode == "measured":
                    rows = [
                        (p, np.asarray(t["polygon"]), t["rule"])
                        for (p, _, _), t in zip(rows, rules["pieces"], strict=True)
                    ]
                photos[uid] = measure(rows, notes)
                totals.update(photos[uid]["counts"])
            summary[mode] = {"counts": dict(totals), "photos": photos}
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    out = cli.parse_args().folder
    reports = check(out / "automatic.zip")
    (out / "hands.json").write_text(json.dumps(reports, indent=2) + "\n")
    for mode, report in reports.items():
        print(mode, report["counts"])
