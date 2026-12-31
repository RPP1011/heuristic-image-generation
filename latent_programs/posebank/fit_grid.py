"""Equal-budget contour fitting to the independent drawings. See FIT.md."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from partfirst.fetch import DEVELOPMENT, FRESH

CACHE = Path("cache/posebank")
TEST = Path("cache/partfirst/test.json")
BANK = Path("run/posebank/bank.bin")
OUT = Path("run/posebank/fit.json")
SEED = 71821
DRAWS = 10_000
CENTER = 12


def ink(paths):
    """Rasterize decoded or human polylines with the same units and pen."""
    points = np.concatenate(paths)
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    span = (high - low).max()
    scale = 113 / span if span else 1
    image = np.zeros((128, 128), np.uint8)
    for path in paths:
        xy = np.rint(63.5 + (path - center) * scale).astype(np.int32)
        if len(xy) == 1:
            image[xy[0, 1], xy[0, 0]] = 1
        else:
            cv.polylines(image, [xy], False, 1, 1, cv.LINE_8)
    return image


def contours(images):
    fields = np.stack([distance_transform_edt(1 - im) for im in images]).reshape(
        len(images), -1
    )
    pixels = images.reshape(len(images), -1)
    return pixels / pixels.sum(axis=1, keepdims=True), fields


def distances(left, right):
    a, da = contours(left)
    b, db = contours(right)
    return (a @ db.T + da @ b.T) / 2


def grid_points(meta):
    data = (CACHE / meta["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError("Stale grid coordinates")
    masks = np.array(meta["masks"])
    if len(meta["active"]) >= 2:
        active = masks[1:, meta["active"]]
        assert (active[:, 0] == 1).all() and (active.min(axis=1) == -1).all()
    return np.frombuffer(data, dtype="<f4").reshape(9, 25, masks.shape[1], 64, 2)


def fit(meta, sketches):
    grids = grid_points(meta)
    assert np.all(grids[:, CENTER] == grids[0, CENTER])
    poses = np.stack([ink(paths) for grid in grids for paths in grid])
    targets = np.stack([ink([np.asarray(path).T for path in d]) for d in sketches])
    refs = np.concatenate([targets, targets[:, :, ::-1], poses[CENTER : CENTER + 1]])
    d = distances(poses, refs).reshape(9, 25, len(refs))
    assert np.all(d[:, CENTER, -1] == 0)
    motion = np.delete(d[:, :, -1], CENTER, axis=1).mean(axis=1)
    scores = d[:, :, :-1].reshape(9, 25, 2, len(sketches)).min(axis=2)
    best = scores.min(axis=1)
    neutral = scores[0, CENTER]
    assert (best <= neutral + 1e-10).all()
    learned, scrambled = best[0], best[1:].mean(axis=0)
    row = {
        "neutral": neutral.mean(),
        "learned": learned.mean(),
        "scrambled": scrambled.mean(),
        "learned_motion": motion[0],
        "scrambled_motion": motion[1:].mean(),
    }
    # Training and scoring never consume the fitted codes. Keep them for audit.
    details = {
        "active": len(meta["active"]),
        "masks": meta["masks"][1:],
        "distinct_masks": len(set(map(tuple, meta["masks"][1:]))),
        "means": {k: round(float(v), 7) for k, v in row.items()},
        "settings": scores[0].argmin(axis=0).tolist(),
        "errors": {
            k: v.round(5).tolist()
            for k, v in {
                "neutral": neutral,
                "learned": learned,
                "scrambled": scrambled,
            }.items()
        },
        "replicate_means": best[1:].mean(axis=1).round(7).tolist(),
    }
    return row, details


def summarize(rows, names, rng):
    draws = rng.integers(len(names), size=(DRAWS, len(names)))
    values = {k: np.array([rows[w][k] for w in names]) for k in rows[names[0]]}
    for a, b in (
        ("scrambled", "learned"),
        ("neutral", "learned"),
        ("neutral", "scrambled"),
        ("scrambled_motion", "learned_motion"),
    ):
        values[a + "_minus_" + b] = values[a] - values[b]
    summary = {}
    for name, v in values.items():
        bounds = np.percentile(v[draws].mean(axis=1), [2.5, 97.5])
        stats = {
            "estimate": round(float(v.mean()), 7),
            "ci95": bounds.round(7).tolist(),
        }
        if "_minus_" in name:
            stats.update(
                positive=int((v > 1e-10).sum()),
                negative=int((v < -1e-10).sum()),
                tied=int((abs(v) <= 1e-10).sum()),
            )
        summary[name] = stats
    return dict(nouns=len(names), **summary)


def run():
    cv.setNumThreads(1)
    meta_path = CACHE / "grid.json"
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (BANK, TEST, meta_path)
    }
    meta = json.loads(meta_path.read_text())
    test = json.loads(TEST.read_text())
    assert meta["bank_sha256"] == hashes["bank.bin"] and meta["seed"] == SEED
    steps = [-127, -64, 0, 64, 127]
    assert (
        meta["grid"] == [[x, y] for x in steps for y in steps]
        and meta["replicates"] == 8
    )
    assert set(meta["words"]) == set(test) == set(DEVELOPMENT + FRESH)
    assert all(len(v) == 48 for v in test.values())
    rows, per_word = {}, {}
    for word, m in meta["words"].items():
        rows[word], per_word[word] = fit(m, test[word])
    rng = np.random.default_rng(SEED)
    splits = {
        "development": summarize(rows, DEVELOPMENT, rng),
        "fresh": summarize(rows, FRESH, rng),
    }
    report = {
        "input_sha256": hashes,
        "seed": SEED,
        "bootstrap_draws": DRAWS,
        "grid": meta["grid"],
        "replicates": meta["replicates"],
        "splits": splits,
        "per_word": per_word,
    }
    OUT.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(splits, indent=2))


if __name__ == "__main__":
    run()
