"""Recheck previously measured outlines and test alternative boundary grammars."""

import json

import cv2 as cv
import numpy as np

from . import feedback_checks, repeat_feedback
from .catalog import ROOT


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
