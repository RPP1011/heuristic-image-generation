"""Freeze proposals for every spoken test occurrence before opening annotations."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from affinity.features import describe
from contours.support import preview
from contours.timing import events
from quality.data import targets

from .cut import METHODS, predict
from .data import CACHE, OUT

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
        variants, flag = predict(im, event, field, controls=True)
        views = np.stack(
            [
                cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
                for m in variants
            ]
        )
        masks.append((uid, w, views, flag))
    return masks


if __name__ == "__main__":
    data = orjson.loads((CACHE / "test.json").read_bytes())
    with ProcessPoolExecutor(max_workers=3) as pool:
        batches = pool.map(proposals, data.keys(), data.values(), chunksize=6)
        rows = []
        for i, batch in enumerate(batches):
            rows.extend(batch)
            if (i + 1) % 250 == 0:
                print(i + 1, len(rows), flush=True)
        ids, names, fields, flags = zip(*rows, strict=True)
    np.savez_compressed(
        OUT / "proposals.npz",
        ids=ids,
        names=names,
        methods=METHODS,
        fallback=flags,
        fields=np.packbits(fields, axis=-1),
    )
    print(len(ids), len(set(ids)), len(set(names)))
