"""Optional iterative structural encoder. Keep the initial and revised latents."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import feedback_checks, repeat_feedback
from .catalog import ROOT
from .cli import save
from .coverage_study import latent
from .frames import content_box, detect
from .library import Library
from .observe import read_image
from .room_rules import search_rgb, segment


def revise(rows, size, image, thumbnail):
    """One sibling search, then up to three segmentation updates for each shape."""
    expanded = next(repeat_feedback.rounds(rows, size, thumbnail, passes=1))
    chosen, decisions = feedback_checks.verified(expanded, size, image)
    return expanded, chosen, decisions


def grammar_variant(rows, size, thumbnail, mode):
    """Evaluate a boundary grammar directly on the initial root outlines."""
    from .grammar_segments import Production, refine

    if mode not in ("strict", "voted"):
        raise ValueError("Unknown grammar")
    saved = json.loads((ROOT / "run/shared_vocab/grammar_segments.json").read_bytes())
    grammar = [
        Production(tuple(r["pattern"]), r["argument"], r["photos"]) for r in saved[mode]
    ]
    gray = cv.cvtColor(thumbnail, cv.COLOR_RGB2GRAY)
    factor = np.asarray(gray.shape[::-1]) / size
    changed = {}
    results = rows.copy()
    for j, (part, q, info) in enumerate(rows):
        if "parent" in part or "role" not in part:
            continue
        poly = np.asarray(q) * factor
        replacement, actions = refine(gray, poly, grammar)
        if not np.array_equal(replacement, poly):
            results[j] = (part, replacement / factor, info)
            changed[j] = actions
    return results, changed


def encode(rgb, version, *, grammar=None):
    """Run the structural branch directly. Only the trace stores diagnostic scores."""
    x, y, r, b = content_box(rgb)
    image = rgb[y:b, x:r]
    size = np.array(image.shape[1::-1])
    items, _ = segment(image, detect(image))
    rows = [(part, q, info.get("rule", "")) for part, q, info in items]
    thumbnail = search_rgb(image)
    expanded, chosen, decisions = revise(rows, size, image, thumbnail)
    states = {
        name: latent(size, stage, version)
        for name, stage in (
            ("initial", rows),
            ("neighbors", expanded),
            ("verified", chosen),
        )
    }
    trace = {
        "frame": [int(k) for k in (x, y, r, b)],
        "added": len(expanded) - len(rows),
        "rules": [t for _, _, t in expanded],
        "decisions": decisions,
    }
    if grammar:
        variant, actions = grammar_variant(rows, size, thumbnail, grammar)
        states["grammar"] = latent(size, variant, version)
        trace["grammar"] = {"mode": grammar, "actions": actions}
    return states, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--grammar",
        choices=("strict", "voted"),
        help="Also evaluate a separate grammar on the initial scene.",
    )
    args = parser.parse_args()
    lib = Library()
    states, trace = encode(read_image(args.image), lib.version, grammar=args.grammar)
    args.destination.mkdir(exist_ok=False, parents=True)
    for stage, z in states.items():
        save(args.destination / stage, lib, z)
    (args.destination / "feedback.json").write_text(json.dumps(trace, indent=2) + "\n")


if __name__ == "__main__":
    main()
