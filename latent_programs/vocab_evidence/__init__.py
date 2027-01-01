"""Rule-based whole-image labels. Only grounded observations can cast a vote."""

from functools import lru_cache

import numpy as np


def summarize(latent, source):
    """Order labels by visible support. Scores are footprint fractions, not probabilities."""
    from shared_vocab.residual import evidence_mask

    x, y, r, b = source["content_box"]
    groups = {}
    uncertain = set()
    for i, entry in enumerate(latent["instances"]):
        groups[f"/instances/{i}"] = entry["concept"]
    pieces = latent.get("structure", {}).get("pieces", [])
    for i, entry in enumerate(pieces):
        if "role" in entry:
            groups[f"/structure/pieces/{i}"] = entry["role"]

    support = {}
    for path, measurement in source["measurements"].items():
        if path not in groups or measurement.get("unverified"):
            continue
        if measurement.get("uncertain"):
            uncertain.add(groups[path])
        paths = [path]
        if path.startswith("/structure/pieces/"):
            part = pieces[int(path.split("/")[-1])]
            while "parent" in part:
                paths.append(f"/structure/pieces/{part['parent']}")
                part = pieces[part["parent"]]
        for key in paths:
            if key in groups:
                support.setdefault(groups[key], []).append(path)

    rows = {}
    for name, paths in support.items():
        mask = np.zeros((b - y, r - x), bool)
        for path in paths:
            mask |= evidence_mask(source["size"], source["measurements"][path])[
                y:b, x:r
            ]
        if mask.any():
            rows[name] = {
                "fraction": float(mask.mean()),
                "paths": paths,
                "uncertain": name in uncertain,
            }
    scores = {
        k: rows[k]["fraction"]
        for k in sorted(rows, key=lambda k: (-rows[k]["fraction"], k))
    }
    return {
        "method": "visible extent of rule detections",
        "used_for_placement": False,
        "scored": len(scores),
        "top_five": dict(list(scores.items())[:5]),
        "labels": {k: rows[k] for k in scores},
    }


@lru_cache(maxsize=1)
def _observer():
    from shared_vocab.library import Library
    from shared_vocab.observe import Observer

    return Observer(Library())


def rank(rgb_uint8):
    """Return supported names only, largest visible footprint first. Blank inputs can abstain."""
    from .features import content_box

    content_box(rgb_uint8)
    _, meta = _observer().encode(rgb_uint8, evidence=True)
    return {k: v["fraction"] for k, v in meta["global_evidence"]["labels"].items()}
