"""Use the same structural field in novel scenes and in learning the word poses."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from affinity.features import describe
from contours.support import preview
from quality.data import CACHE as PHOTOS
from quality.data import targets
from referents.data import CACHE as SOURCE
from referents.data import OUT as OLD
from referents.speech import cues

from .data import CACHE, ROOT
from .features import features
from .response import METHODS, infer


def read(uid, train):
    if train:
        return preview(cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy())
    return cv2.imread(str(CACHE / (uid + ".png")))[:, :, ::-1].copy()


def support(uid, w):
    return CACHE / "support" / f"{uid}-{w}.npy"


def training(item):
    cv2.setNumThreads(1)
    uid, words, phase = item
    rows = orjson.loads((SOURCE / "speech" / (uid + ".json")).read_bytes())
    rgb = read(uid, True)
    x = features(rgb)
    field = describe(rgb)
    result = {}
    for event, cue in cues(rows, words):
        word = event[0]
        (mask,), responses = infer(rgb, field, x, event, cue, phase, train=True)
        assert mask.max() >= 0.5
        np.save(support(uid, word), mask)
        # Agreement with the structure specific to the term relative to the scene.
        score = responses[-1] - responses[0]
        inside = float((score * mask).sum() / mask.sum())
        outside = float((score * (1 - mask)).sum() / max(1, (1 - mask).sum()))
        result[word] = round(inside - outside, 6)
    assert set(result) == words
    return uid, result


def train():
    (CACHE / "support").mkdir(exist_ok=True, parents=True)
    for phase in ["fit", "lessons"]:
        scores = json.loads((OLD / (phase + "-scores.json")).read_text())
        pairs = defaultdict(set)
        for word, d in scores.items():
            for uid in d:
                pairs[uid].add(word)
        output = defaultdict(dict)
        jobs = [(k, v, phase) for k, v in sorted(pairs.items())]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for i, (uid, record) in enumerate(pool.map(training, jobs, chunksize=6)):
                for w, delta in record.items():
                    output[w][uid] = scores[w][uid] + [delta]
                if (i + 1) % 300 == 0:
                    print(phase, i + 1, len(jobs), flush=True)
        assert all(output[w].keys() == d.keys() for w, d in scores.items())
        (ROOT / (phase + "-scores.json")).write_text(
            json.dumps(output, sort_keys=True, indent=1) + "\n"
        )


SPEC = targets()
WORDS = set(SPEC["words"]) | set(SPEC["lessons"])


def proposals(item):
    cv2.setNumThreads(1)
    uid, rows = item
    found = list(cues(rows, WORDS))
    if not found:
        return []
    rgb = read(uid, False)
    x = features(rgb)
    field = describe(rgb)

    def resize(v):
        return cv2.resize(v, (32, 32), interpolation=cv2.INTER_AREA)

    result = []
    for ev, cue in found:
        w = ev[0]
        views, scores = infer(
            rgb, field, x, ev, cue, "fit" if w in SPEC["words"] else "lessons"
        )
        masks = np.stack([resize(a) >= 0.5 for a in views])
        heat = np.stack([resize(a) for a in scores])
        result.append(
            (
                uid,
                w,
                np.packbits(masks, axis=-1),
                np.rint(4096 * heat).clip(-32768, 32767).astype("int16"),
            )
        )
    return result


def heldout():
    data = orjson.loads((CACHE / "test.json").read_bytes())
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, group in enumerate(pool.map(proposals, data.items(), chunksize=6)):
            rows.extend(group)
            if (i + 1) % 400 == 0:
                print("test", i + 1, len(rows), flush=True)
    ids, names, fields, heat = zip(*rows, strict=True)
    print(len(ids), len(set(ids)), len(set(names)), flush=True)
    np.savez_compressed(
        ROOT / "proposals.npz",
        ids=ids,
        names=names,
        fields=fields,
        heat=heat,
        methods=METHODS,
    )


if __name__ == "__main__":
    import sys

    {"train": train, "test": heldout}[sys.argv[1]]()
