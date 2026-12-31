"""Retain the 32x32 measurements at the point the prior discarded spatial detail."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from backdrops.fit import combine, context, resize
from claims.propose import proposal, removed
from confluence.data import ROOT as PREVIOUS
from confluence.measure import snapshot
from discovery.freeze import digest
from quality.data import CACHE as PHOTOS
from quality.data import targets

from .data import ROOT


def term(item):
    cv2.setNumThreads(1)
    word, records = item

    @lru_cache(None)
    def source(uid):
        rgb = cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy()
        return context(rgb, proposal(uid, word))

    rows = []
    for m in records:
        samples = []
        for uid, flip in zip(m["sources"], m["mirror"], strict=True):
            color, power, *extra = source(uid)
            if flip:
                color, power = color[:, ::-1], power[:, ::-1]
            samples.append((color, power, *extra))
        field, _, diag = combine(samples)
        assert all(m[key] == v for key, v in diag.items())
        rows.append(field)
    return word, rows


def stage(phase):
    groups = json.loads((PREVIOUS / (phase + "-sources.json")).read_text())
    spec = targets()
    for w, items in groups.items():
        allowed = set(spec["train"] if phase == "base" else spec["lessons"][w])
        assert all(
            len(set(m["sources"])) == 3 and set(m["sources"]) <= allowed for m in items
        )
    with ProcessPoolExecutor(3) as pool:
        records = dict(pool.map(term, groups.items()))
    words = []
    colors = []
    for word, modes in records.items():
        words.extend([word] * len(modes))
        colors.extend(modes)
    with np.load(PREVIOUS / (phase + ".npz")) as f:
        assert np.array_equal(f["words"], words)
        np.testing.assert_array_equal([resize(c, 16) for c in colors], f["statistics"])
    np.savez_compressed(ROOT / (phase + ".npz"), words=words, statistics=colors)
    print(phase, len(words), flush=True)


def hashes():
    paths = [ROOT / "base.npz", ROOT.parent / "backdrops/weights.json"]
    return {**snapshot(), **{str(p): digest(p) for p in paths}}


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    removed()
    stage("base")
    prior = hashes()
    stage("lessons")
    assert prior == hashes()
    (ROOT / "retention.json").write_text(
        json.dumps({"before": prior, "after": hashes()}, indent=1) + "\n"
    )
