"""Freeze appearance statistics on previous inferred supports, without any labels."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from recurrence.data import ROOT as PRIOR
from recurrence.propose import read, support

from .data import CACHE, SPLITS
from .features import describe


def extract(row):
    cv2.setNumThreads(1)
    folder, uid, w, mask = row
    if folder is None:
        rgb = read(uid, True)
        mask = np.load(support(uid, w))
    else:
        rgb = cv2.imread(str(Path("cache", folder, uid + ".png")))[:, :, ::-1].copy()
    return describe(rgb, mask)


def jobs():
    for split in ("fit", "lessons"):
        table = json.loads((PRIOR / (split + "-scores.json")).read_bytes())
        yield (
            split,
            [(None, k, w, None) for w in sorted(table) for k in sorted(table[w])],
        )
    for split, (file, method) in SPLITS.items():
        with np.load(Path("run", split, file + ".npz")) as f:
            idx = f["methods"].tolist().index(method)
            masks = np.unpackbits(f["fields"][:, idx], axis=-1)
            yield (
                split,
                [
                    (split, str(k), str(w), m)
                    for k, w, m in zip(f["ids"], f["names"], masks, strict=True)
                ],
            )


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    seen = set()
    for split, items in jobs():
        ids = [k for _, k, _, _ in items]
        assert not seen.intersection(ids)
        seen.update(ids)
        with ProcessPoolExecutor(max_workers=3) as workers:
            rows = list(workers.map(extract, items, chunksize=12))
        g, x, y = next(r for r in rows if r is not None)
        valid = np.array([r is not None for r in rows])
        empty = (-10.0, np.zeros_like(x), np.zeros_like(y))
        g, x, y = zip(*(row or empty for row in rows), strict=True)
        np.savez(
            CACHE / (split + ".npz"),
            ids=ids,
            words=[w for _, _, w, _ in items],
            valid=valid,
            g=g,
            x=x,
            y=y,
        )
        print(split, len(ids), valid.sum(), flush=True)


if __name__ == "__main__":
    run()
