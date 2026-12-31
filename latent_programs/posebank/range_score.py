"""Evaluate the already calibrated per-noun grids. No optimization of ranges."""

import hashlib
import json

import cv2 as cv
import numpy as np

from .fit_grid import (
    CACHE,
    CENTER,
    DEVELOPMENT,
    DRAWS,
    FRESH,
    SEED,
    TEST,
    contours,
    ink,
    summarize,
)
from .range_fit import REPORT, SCALES


def compare(word, sketches, pairs, archive):
    targets = np.stack([ink([np.asarray(path).T for path in d]) for d in sketches])
    refs = np.concatenate((targets, targets[:, :, ::-1]))
    b, db = contours(refs)
    errors = {}
    motion = np.zeros((8, 2))
    score = np.zeros((8, 2, len(targets)))
    for i, pair in enumerate(pairs):
        for j, grid in enumerate(pair):
            mask = i + 1 if j else 0
            motion[i, j] = grid["motion"]
            for t, p in grid["scales"]:
                key = f"{word}:{mask}:{t}"
                if key not in errors:
                    ims = np.unpackbits(archive[key], axis=2)
                    a, da = contours(ims)
                    d = ((a @ db.T + da @ b.T) / 2).reshape(25, 2, -1)
                    errors[key] = d.min(axis=(0, 1))
                    neutral = d[CENTER].min(axis=0)
                score[i, j] += p * errors[key]
            grid["error"] = round(float(score[i, j].mean()), 7)
    assert (score <= neutral + 1e-10).all()
    row = {
        "neutral": neutral.mean(),
        "learned": score[:, 0].mean(),
        "scrambled": score[:, 1].mean(),
        "learned_motion": motion[:, 0].mean(),
        "scrambled_motion": motion[:, 1].mean(),
    }
    return {
        "means": {k: round(float(v), 7) for k, v in row.items()},
        "pairs": pairs,
        "worst_motion_gap": float(abs(motion[:, 0] - motion[:, 1]).max()),
    }, row


def run():
    cv.setNumThreads(1)
    pairs = json.loads(SCALES.read_text())
    data = json.loads(TEST.read_text())
    assert set(pairs) == set(data) == set(DEVELOPMENT + FRESH)
    assert all(len(d) == 48 for d in data.values())
    rows, details = {}, {}
    with np.load(CACHE / "ranges.npz", allow_pickle=False) as archive:
        for word, grids in pairs.items():
            details[word], rows[word] = compare(word, data[word], grids, archive)
    rng = np.random.default_rng(SEED)
    splits = {
        "development": summarize(rows, DEVELOPMENT, rng),
        "fresh": summarize(rows, FRESH, rng),
    }
    for split, names in zip(splits.values(), (DEVELOPMENT, FRESH)):
        split["max_abs_motion_gap"] = max(details[w]["worst_motion_gap"] for w in names)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [CACHE / "grid.json", SCALES, TEST]
    }
    results = {
        "splits": splits,
        "seed": SEED,
        "bootstrap_draws": DRAWS,
        "input_sha256": hashes,
        "per_word": details,
    }
    REPORT.write_text(
        json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(splits)


if __name__ == "__main__":
    run()
