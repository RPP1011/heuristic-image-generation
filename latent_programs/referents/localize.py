"""Freeze proposals for every spoken test occurrence before opening annotations."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from affinity.features import describe
from contours.support import preview
from quality.data import targets

from .data import CACHE, OUT
from .memory import rule
from .speech import cues
from .support import METHODS, predict

SPEC = targets()
WORDS = set(SPEC["words"]) | set(SPEC["lessons"])


def proposals(uid, rows):
    cv2.setNumThreads(1)
    found = list(cues(rows, WORDS))
    if not found:
        return []
    im = preview(cv2.imread(str(CACHE / (uid + ".jpg")))[:, :, ::-1].copy())
    masks = []
    field = describe(im)
    for event, cue in found:
        w = event[0]
        phase = "fit" if w in SPEC["words"] else "lessons"
        variants = predict(im, event, cue, phase, field, controls=True)
        flag = [event[1], float(cue[0] @ rule())]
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
        speech=flags,
        fields=np.packbits(fields, axis=-1),
    )
    print(len(ids), len(set(ids)), len(set(names)))
