"""Match visible grid displacement before loading evaluation drawings. See RANGE.md."""

import hashlib
import json
import subprocess

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .fit_grid import BANK, CACHE, CENTER, OUT, grid_points, ink

SCALES = CACHE / "ranges.json"
REPORT = OUT.with_name("range.json")


def decode_grid(proc, word, mask, scale, shape):
    proc.stdin.write((json.dumps([word, mask, scale]) + "\n").encode())
    proc.stdin.flush()
    raw = proc.stdout.read(int(np.prod(shape)) * 4)
    return np.frombuffer(raw, dtype="<f4").reshape(shape)


def motion(images):
    # Same Euclidean nearest-ink distance as FIT, evaluated on occupied pixels.
    neutral = np.argwhere(images[CENTER])
    ref = cKDTree(neutral)
    terms = []
    for i, im in enumerate(images):
        if i != CENTER:
            points = np.argwhere(im)
            terms.append(
                (ref.query(points)[0].mean() + cKDTree(points).query(neutral)[0].mean())
                / 2
            )
    return float(np.mean(terms))


def bracket(target, get):
    top = get(127)
    if top <= target:
        return [[127, 1.0]]
    lo, hi = 1, 127
    probe = int(np.clip(round(127 * target / top), 2, 126))
    while hi - lo > 1:
        value = get(probe)
        if value == target:
            return [[probe, 1.0]]
        if value < target:
            lo = probe
        else:
            hi = probe
        probe = (lo + hi) // 2
    if lo == 1:
        return [[hi, 1.0]]
    p = (target - get(lo)) / (get(hi) - get(lo))
    return [[lo, 1 - p], [hi, p]]


def calibrate(proc, word, meta):
    full = grid_points(meta)
    cache = {}

    def measure(mask, t):
        key = (mask, t)
        if key not in cache:
            paths = (
                full[mask]
                if t == 127
                else decode_grid(proc, word, mask, t, full[0].shape)
            )
            assert np.array_equal(paths[CENTER], full[0, CENTER])
            images = np.stack([ink(p) for p in paths])
            cache[key] = motion(images), np.packbits(images, axis=2)
        return cache[key][0]

    pairs, retained = [], {}
    for i in range(1, 9):
        target = min(measure(0, 127), measure(i, 127))
        pair = []
        for mask in (0, i):
            scales = bracket(target, lambda t, mask=mask: measure(mask, t))
            average = sum(p * measure(mask, t) for t, p in scales)
            pair.append({"scales": scales, "motion": average})
            for t, _ in scales:
                retained[mask, t] = cache[mask, t][1]
        pairs.append(pair)
    return pairs, retained


def calibrate_all():
    meta = json.loads((CACHE / "grid.json").read_text())
    assert hashlib.sha256(BANK.read_bytes()).hexdigest() == meta["bank_sha256"]
    calibration, poses = {}, {}
    with subprocess.Popen(
        ["node", "posebank/range_grid.mjs"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        for word, m in meta["words"].items():
            calibration[word], poses[word] = calibrate(proc, word, m)
        proc.stdin.close()
        assert proc.wait() == 0
    SCALES.write_text(json.dumps(calibration, allow_nan=False))
    return poses


if __name__ == "__main__":
    cv.setNumThreads(1)
    all_images = calibrate_all()
    # Keep generated, packed rasters in the ignored cache for the scoring pass.
    np.savez(
        CACHE / "ranges.npz",
        **{
            f"{w}:{i}:{t}": x
            for w, grids in all_images.items()
            for (i, t), x in grids.items()
        },
    )
    print("Calibration saved")
