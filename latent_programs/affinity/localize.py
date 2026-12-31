"""Freeze proposals for every spoken test occurrence before opening annotations."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from contours.support import preview
from contours.timing import events
from quality.data import targets

from .data import CACHE, OUT
from .features import describe
from .support import METHODS, propose

SPEC = targets()
WORDS = set(SPEC["words"]) | set(SPEC["lessons"])


def proposals(uid, rows):
    cv2.setNumThreads(1)
    found = list(events(rows, WORDS))
    if not found:
        return []
    im = preview(cv2.imread(str(CACHE / (uid + ".jpg")))[:, :, ::-1].copy())
    masks = []
    field = describe(im)
    for event in found:
        w = event[0]
        variants = propose(im, event, field, all_methods=True)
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
