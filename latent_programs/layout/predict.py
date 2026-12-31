"""All original word pairs, four directions and four seeds, before annotation access."""

import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np

from affinity.generate import subject
from backdrops.generate import vocabulary
from contours.generate import draw
from discovery.review import SET
from quality.generate import place as old_place

from .data import ROOT
from .place import MODES, arrange, describe, metadata, place

RELS = ("left of", "right of", "above", "below")


@cache
def single(word, seed):
    modes = vocabulary(False)[word]
    index, rng = draw(word, seed, 0, modes)
    g, size, _ = subject(modes[index], rng, True, 1, np.zeros(3))
    return g, size, describe(g)


def batch(pair):
    cv2.setNumThreads(1)
    out = []
    for seed in SET["seeds"]:
        objects, extents, shapes = zip(*(single(w, seed) for w in pair), strict=True)
        by_rel = []
        for phrase in RELS:
            rel = phrase.split()[0]
            # Replay the previous planner's random stream, excluding colors.
            groups = [g.copy() for g in objects]
            rng = np.random.default_rng(seed)
            rng.uniform(0.95, 1.06)
            rng.normal(0, 0.43, 3)
            old_place(groups, extents, rel, rng)
            place(groups, pair, rel, seed, "prior")
            frames = [[g[k] for k in ("x", "y", "width", "height")] for g in groups]
            candidates = [metadata(shapes, frames)]
            for mode in MODES[1:]:
                candidates.append(
                    metadata(shapes, arrange(shapes, pair, rel, seed, mode))
                )
            by_rel.append(candidates)
        out.append(by_rel)
    return out


if __name__ == "__main__":
    pairs = list(itertools.combinations(sorted(SET["words"]), 2))
    results = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, items in enumerate(pool.map(batch, pairs, chunksize=8)):
            results.append(items)
            if (i + 1) % 400 == 0:
                print(i + 1, flush=True)
    out = np.array(results)
    assert np.isfinite(out).all() and out.shape == (2016, 4, 4, 4, 2, 3)
    assert np.array_equal(out[:, :, ::2, :, :, 0], out[:, :, 1::2, :, :, 0])
    np.savez_compressed(
        ROOT / "predictions.npz",
        pairs=pairs,
        relations=RELS,
        seeds=SET["seeds"],
        methods=MODES,
        values=out,
    )
