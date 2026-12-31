"""Separate training and validation arrays for the vocabulary experiment."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from codec import heldout
from fetch import fetch, urls
from prepare import CACHE, DATA, prepare
from validation_grids import BASE, FILES


def data():
    DATA.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    source = [entry for entry in urls() if entry[0].startswith("coco")][:2]
    jobs = source + [(f, BASE + f) for f in FILES]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as pool:
        list(pool.map(prepare, [DATA / f for f, _ in jobs]))

    def combine(items):
        arrays = [np.load(CACHE / (f[:-8] + ".npz")) for f, _ in items]
        return [np.concatenate([a[k] for a in arrays]) for k in ("id", "x")]

    ids, x = combine(source)
    val, y = combine(jobs[2:])
    assert len(set(val)) == len(val) == 4952 and not set(val).intersection(ids)
    mask = ~heldout(ids)
    assert len(set(ids)) == len(ids)
    print("Fit", mask.sum(), "validation", len(y))
    return x[mask], y, val


if __name__ == "__main__":
    x, y, ids = data()
    np.savez(CACHE / "evolve.npz", x=x, y=y, ids=ids)
