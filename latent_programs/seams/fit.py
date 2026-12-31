"""Keep all three views and reflections unchanged for every mode."""

import hashlib
import json
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import fit, pool
from affinity.generate import ROOT as PREVIOUS
from contours.fit import hashes as earlier_hashes
from contours.fit import view as observe
from gestures.fixed import triples

from .cut import predict
from .data import CACHE, OUT


def path(uid, word):
    return CACHE / "support" / f"{uid}-{word}.npy"


def view(record):
    uid, event = record
    return observe(record, lambda im, e: np.load(path(uid, event[0])))


def match(item):
    cv2.setNumThreads(1)
    word, records = item
    mapping = dict(records)

    @lru_cache(maxsize=20)
    def get(uid):
        def segment(im, e):
            mask = predict(im, e)
            np.save(path(uid, word), mask)
            return mask

        return observe((uid, mapping[uid]), segment)

    batches = []
    for m in triples()[word]:
        group = [
            (get(uid), flip)
            for uid, flip in zip(m["sources"], m["mirror"], strict=True)
        ]
        result = pool(group)
        assert all(result[3][field] == m[field] for field in ("sources", "mirror"))
        batches.append(result)
    return word, batches


def snapshot():
    hashes = earlier_hashes()
    hashes.pop("run/contours/base.npz")
    for p in [PREVIOUS / "weights.json", OUT / "base.npz"]:
        hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


if __name__ == "__main__":
    (CACHE / "support").mkdir(exist_ok=True, parents=True)
    fit("fit", "base", OUT, match)
    before = snapshot()
    fit("lessons", "lessons", OUT, match)
    assert before == snapshot()
    (OUT / "retention.json").write_text(
        json.dumps({"before": before, "after": snapshot()}, indent=1) + "\n"
    )
