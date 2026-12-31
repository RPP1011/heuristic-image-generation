"""Produce masks before reading annotations. Fit and test use the same refinement."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from affinity.features import describe
from quality.data import targets
from recurrence.data import ROOT as PRIOR
from recurrence.features import features
from recurrence.propose import read, support
from recurrence.response import infer
from referents.data import CACHE as SPEECH
from referents.speech import cues
from seams.cut import refine

from .data import CACHE, ROOT
from .support import METHODS, partition

SPEC = targets()
TERMS = set(SPEC["words"]) | set(SPEC["lessons"])


def path(uid, w):
    return CACHE / "support" / (uid + "-" + w + ".npy")


def train(item):
    cv2.setNumThreads(1)
    uid, words = item
    rows = orjson.loads((SPEECH / "speech" / (uid + ".json")).read_bytes())
    image = read(uid, True)
    field = describe(image)
    result = {}
    for event, cue in cues(rows, words):
        w = event[0]
        before = np.load(support(uid, w))
        after = partition(image, field, event, cue, before, controls=False)
        assert after.max() >= 0.5
        np.save(path(uid, w), after)
        a = after >= 0.5
        b = before >= 0.5
        result[w] = [int(a.sum()), int(b.sum()), int((a & b).sum())]
    assert set(result) == set(words)
    return uid, result


def training():
    (CACHE / "support").mkdir(parents=True, exist_ok=True)
    for phase in ["fit", "lessons"]:
        table = json.loads((PRIOR / (phase + "-scores.json")).read_bytes())
        jobs = defaultdict(set)
        for w, records in table.items():
            if phase == "lessons":
                assert len(records) == 8 and set(records) == set(SPEC["lessons"][w])
            for k in records:
                jobs[k].add(w)
        output = {}
        with ProcessPoolExecutor(max_workers=3) as pool:
            for i, (uid, res) in enumerate(
                pool.map(train, sorted(jobs.items()), chunksize=4), 1
            ):
                output[uid] = res
                if i % 500 == 0:
                    print(phase, i, len(jobs), flush=True)
        (ROOT / (phase + "-areas.json")).write_text(json.dumps(output, indent=1) + "\n")
        print(phase, len(output), sum(map(len, output.values())))


def original(seed, r, unary, term, edges):
    return [refine(seed, r, unary + term, edges)]


def held(item):
    cv2.setNumThreads(1)
    uid, rows = item
    events = list(cues(rows, TERMS))
    if not events:
        return []
    rgb = cv2.imread(str(CACHE / (uid + ".png")))[:, :, ::-1].copy()
    field = describe(rgb)
    x = features(rgb)
    out = []
    for event, cue in events:
        w = event[0]
        phase = "fit" if w in SPEC["words"] else "lessons"
        (seed,), _ = infer(rgb, field, x, event, cue, phase, constrain=original)
        estimates = partition(rgb, field, event, cue, seed, controls=True)
        masks = np.stack(
            [
                cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
                for im in estimates
            ]
        )
        out.append((uid, w, np.packbits(masks, axis=-1)))
    return out


def testing():
    data = orjson.loads((CACHE / "test.json").read_bytes())
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, group in enumerate(pool.map(held, sorted(data.items()), chunksize=5), 1):
            rows.extend(group)
            if i % 500 == 0:
                print(i, len(rows), flush=True)
    ids, names, fields = zip(*rows, strict=True)
    assert len(set(zip(ids, names, strict=True))) == len(ids)
    np.savez_compressed(
        ROOT / "predictions.npz", ids=ids, names=names, fields=fields, methods=METHODS
    )
    print(len(set(ids)), len(ids), len(set(names)))


if __name__ == "__main__":
    import sys

    {"train": training, "test": testing}[sys.argv[1]]()
