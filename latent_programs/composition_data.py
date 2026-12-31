"""Rebuild PR #1's exact COCO queries and cache quantized cells for composition fitting."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fetch import fetch, urls
from prepare import CACHE, DATA, prepare


def ingest(entry):
    fetch(entry)
    prepare(DATA / entry[0])


def quantize():
    import torch

    from codec import color_code, heldout
    from grammar import assignment, batches, dc

    rng = np.random.default_rng(52)
    book = torch.tensor(np.load("run/book.npy"), device="cuda")
    for path in sorted(CACHE.glob("coco*.npz")):
        codes, sources, queries = [], [], []
        for x, ids in batches(path):
            pair = assignment(x, book)
            colors = color_code(dc(x))
            code = np.concatenate(
                (colors, (pair % 256)[..., None], (pair // 256)[..., None]), -1
            )
            codes.append(code.astype(np.uint8))
            sources.extend(ids)
            query = np.full((len(ids), 12), -1, np.int16)
            # Same sampling order and seed as grammar.learn_visual, including unused draws.
            test = heldout(ids)
            for subset in (~test, test):
                for i in rng.choice(
                    np.flatnonzero(subset), min(2, subset.sum()), replace=False
                ):
                    valid = np.flatnonzero(pair[i].ravel() >= 256)
                    if len(valid) >= 12:
                        query[i] = rng.choice(valid, 12, replace=False)
            queries.append(query)
        np.savez(
            CACHE / ("grid" + path.name[4:]),
            code=np.concatenate(codes),
            source=sources,
            q=np.concatenate(queries),
        )
        print("encoded", path, flush=True)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    entries = [pair for pair in urls() if pair[0].startswith("coco")]
    assert len(entries) == 40
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(ingest, entries))
    quantize()
