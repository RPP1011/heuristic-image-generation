"""Replay face gates on RGB and on an externally supplied center, for evaluation only."""

import argparse
import json
from pathlib import Path

import cv2

from .catalog import ROOT
from .feline import (
    MIN_COARSE,
    MIN_COMBINED,
    MIN_EAR,
    MIN_PAIR,
    detect,
    face,
    peak,
    score_pair,
    tables,
)
from .generalize_study import image


def trace(gray, guess=None):
    coarse, fine = tables()
    if guess is None:
        raw, x, y, w, _ = detect(gray, coarse)[0]
    else:
        x, y, w = guess
    value, cx, cy, size, angle, _ = peak(gray, x, y, w, fine)
    ear_scores = [q[0] for q in score_pair(face(gray, cx, cy, size, angle))]
    result = {
        "seed": [float(x), float(y), float(w)],
        "refined_center": [float(cx), float(cy)],
        "size": float(size),
        "refined_score": value,
        "ear_strength": ear_scores,
        "ear_pass": bool(min(ear_scores) >= MIN_EAR and sum(ear_scores) >= MIN_PAIR),
    }
    if guess is None:
        result["coarse_score"] = raw
        result["first_rejection"] = (
            "coarse"
            if raw < MIN_COARSE
            else "combined"
            if raw + value < MIN_COMBINED
            else "ears"
            if not result["ear_pass"]
            else None
        )
    return result


def replay(folder):
    notes = json.loads((ROOT / "run/shared_vocab/cat_review.json").read_bytes())
    report = json.loads((folder / "heads.json").read_bytes())["photos"]
    rows = {}
    for uid, targets in notes.items():
        if not targets:
            continue
        fresh = not (ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png").exists()
        gray = cv2.cvtColor(image(int(uid), fresh), cv2.COLOR_RGB2GRAY)
        measured = [trace(g) for g in (gray, gray[:, ::-1])]
        matches = {m["target"] for m in report[uid]["matches"]}
        controls = []
        for i, target in enumerate(targets):
            x, y, r, b = target["box"]
            w = max(r - x, b - y) / 0.82
            guess = ((x + r) / 2, (y + b) / 2, w)
            probe = trace(gray, guess)
            controls.append(
                {
                    "matched": i in matches,
                    "review_box": target["box"],
                    "corrected_seed": probe,
                }
            )
        rows[uid] = {
            "original": measured[0],
            "reflected": measured[1],
            "review": controls,
        }
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (args.folder / "head_probes.json").write_text(
        json.dumps(replay(args.folder), indent=2) + "\n"
    )
