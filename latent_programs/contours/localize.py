"""Freeze proposals for every spoken test occurrence before opening annotations."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from quality.data import targets
from quality.fit import box

from .stage import CACHE, OUT
from .support import estimate, preview
from .timing import events

METHODS = ["point", "uniform", "path", "late", "fit"]
SPEC = targets()
WORDS = set(SPEC["words"]) | set(SPEC["lessons"])


def proposals(uid, rows):
    cv2.setNumThreads(1)
    found = list(events(rows, WORDS))
    if not found:
        return []
    im = preview(cv2.imread(str(CACHE / (uid + ".jpg")))[:, :, ::-1].copy())
    masks = []
    for event in found:
        w, _, point, *_ = event
        xy = ((point + 0.5) * im.shape[1::-1] / 32).astype(int)
        cv2.setRNGSeed(int(uid) % 2147483647)
        base = box(im, xy)[0]
        variants = [base] + [estimate(im, event, key) for key in METHODS[1:]]
        views = np.stack(
            [
                cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
                for m in variants
            ]
        )
        masks.append((uid, w, views))
    return masks


if __name__ == "__main__":
    data = orjson.loads((CACHE / "test.json").read_bytes())
    with ProcessPoolExecutor(max_workers=3) as pool:
        batches = pool.map(proposals, data.keys(), data.values(), chunksize=6)
        ids, names, fields = zip(
            *(row for batch in batches for row in batch), strict=True
        )
    np.savez_compressed(
        OUT / "proposals.npz",
        ids=ids,
        names=names,
        methods=METHODS,
        fields=np.packbits(fields, axis=-1),
    )
    print(len(ids), len(set(ids)), len(set(names)))
