"""Vary only how foreground support is estimated within the existing fit."""

import hashlib
import json

import cv2
import numpy as np

from affinity.fit import fit, pool
from affinity.generate import ROOT as PRIOR
from contours.fit import hashes as earlier_hashes
from contours.fit import neighborhoods
from contours.fit import view as old_view

from .choices import predict
from .data import CACHE, OUT


def path(uid, word):
    return CACHE / "support" / f"{uid}-{word}.npy"


def view(record):
    # Exact cached estimates from fit_term for the source resemblance audit.
    uid, _ = record

    def estimate(im, e):
        p = path(uid, e[0])
        return np.load(p) if p.exists() else predict(im, e)

    return old_view(record, estimate)


def fit_term(item):
    cv2.setNumThreads(1)
    word, records = item
    mapping = {id(e): uid for uid, e in records}

    def observe(im, e):
        mask = predict(im, e)
        np.save(path(mapping[id(e)], word), mask)
        return mask

    return word, [pool(batch) for batch in neighborhoods(records, observe)]


def hashes():
    result = earlier_hashes()
    result.pop("run/contours/base.npz")
    for p in (PRIOR / "weights.json", OUT / "weights.json", OUT / "base.npz"):
        result[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    (CACHE / "support").mkdir(exist_ok=True, parents=True)
    fit("fit", "base", OUT, fit_term)
    before = hashes()
    fit("lessons", "lessons", OUT, fit_term)
    after = hashes()
    assert before == after
    (OUT / "retention.json").write_text(
        json.dumps({"before": before, "after": after}, indent=1) + "\n"
    )
