"""Extrapolate from unambiguous, textured sites without an occlusion indicator."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from knowledge.fetch import digest
from transport.features import GRID, SIDE
from transport.match import DIST2, field

from .data import CACHE, ROOT
from .match import OFFSET, descriptor, hide, prediction

METHODS = [
    "coordinates",
    "direct",
    "smooth",
    "unfilled",
    "uniform",
    "misplaced",
    "reliable",
]
LOCAL = np.exp(-DIST2 / (2 * 3.8**2))


def infer(start, source, destination, turned):
    _, a, authority = source
    _, b, _ = destination
    known = authority[:, 0] > 0.055
    mirror = SIDE - 1 - 2 * GRID[:, 0] if turned else np.zeros(len(GRID), "f")
    v = start.reshape(-1, 2).copy()
    if turned:
        v[:, 0] = mirror - v[:, 0]
    # Measure ambiguity against the best alternative at least 3 cells away.
    sim = a @ b.T
    j = np.argmin(((GRID[None] - GRID[:, None] - v[:, None]) ** 2).sum(2), 1)
    main = sim[np.arange(len(GRID)), j]
    runner = np.where(DIST2[j] > 8, sim, -2).max(1)
    credibility = authority[:, 0] * np.exp(
        np.clip(6 * (main - runner) + 3 * main, -3, 3)
    )

    def solve(shift, mass, robust):
        basis = LOCAL * (known * mass)[None]
        w = basis
        for k in range(4 if robust else 1):
            # A weak zero-motion prior remains if no textured neighbor exists.
            target = (w @ shift) / (w.sum(1, keepdims=True) + 0.25)
            if robust and k < 3:
                radius = (25.0, 15.0, 10.0)[k]
                err = target[:, None] - shift[None]
                w = basis / (1 + (err[..., 0] ** 2 + err[..., 1] ** 2) / radius**2)
        updated = np.where(known[:, None], v, target)
        if turned:
            updated[:, 0] = mirror - updated[:, 0]
        return field(updated)

    return [
        solve(v, np.ones_like(credibility), False),
        solve(v[OFFSET], credibility[OFFSET], True),
        solve(v, credibility, True),
    ]


@lru_cache(maxsize=1)
def photos():
    return np.load(CACHE / "held.npy", mmap_mode="r")


@lru_cache(maxsize=256)
def target(k, flip):
    return descriptor(photos()[k, :, :: -1 if flip else 1].copy())


def pair(item):
    cv2.setNumThreads(1)
    i, (a, b) = item
    image = hide(photos()[a].transpose(1, 0, 2), i % 4).transpose(1, 0, 2).copy()
    left = descriptor(image)
    fields, flip = prediction(left, target(b, False), target(b, True), controls=True)
    extra = infer(fields[-1], left, target(b, flip), flip)
    out = np.stack([*fields[:3], fields[-1], *extra])
    assert np.isfinite(out).all() and abs(out).max() < 512
    return np.rint(out * 64).astype("int16"), flip


def run():
    doc = json.loads((ROOT / "held.json").read_bytes())
    assert digest(CACHE / "held.npy") == doc["array"]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, out in enumerate(
            pool.map(pair, enumerate(doc["pairs"]), chunksize=6), 1
        ):
            rows.append(out)
            if i % 256 == 0:
                print(i, flush=True)
    fields, flags = zip(*rows, strict=True)
    np.savez_compressed(
        ROOT / "filled.npz", methods=METHODS, scale=64, delta=fields, flipped=flags
    )


if __name__ == "__main__":
    run()
