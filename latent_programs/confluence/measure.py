"""Measure surroundings on the exact three aligned examples that supplied a pose."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from backdrops.fit import combine, context, resize
from claims.data import ROOT as OLD
from claims.propose import proposal, removed
from discovery.freeze import digest
from quality.data import CACHE as PHOTOS
from quality.data import targets

from .data import ROOT


def term(item):
    cv2.setNumThreads(1)
    word, modes = item

    @lru_cache(None)
    def observation(uid):
        rgb = cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy()
        return context(rgb, proposal(uid, word))

    out = []
    for mode in modes:
        samples = []
        for uid, flip in zip(mode["sources"], mode["mirror"], strict=True):
            surface, energy, *rest = observation(uid)
            if flip:
                surface, energy = surface[:, ::-1], energy[:, ::-1]
            samples.append((surface, energy, *rest))
        color, _, diag = combine(samples)
        out.append(
            (
                resize(color, 16),
                {**diag, "sources": mode["sources"], "mirror": mode["mirror"]},
            )
        )
    return word, out


def measure(phase):
    spec = targets()
    records = json.loads((OLD / (phase + "-sources.json")).read_text())
    for w, modes in records.items():
        allowed = set(spec["train"] if phase == "base" else spec["lessons"][w])
        assert all(
            len(set(m["sources"])) == 3 and set(m["sources"]) <= allowed for m in modes
        )
    meta = {}
    with ProcessPoolExecutor(3) as pool:
        data = dict(pool.map(term, sorted(records.items())))
    with np.load(OLD / (phase + ".npz")) as src:
        names = src["words"]
    samples = []
    for word in names:
        rows = meta.setdefault(word, [])
        s, m = data[word][len(rows)]
        samples.append(s)
        rows.append(m)
    np.savez_compressed(ROOT / (phase + ".npz"), words=names, statistics=samples)
    (ROOT / (phase + "-sources.json")).write_text(json.dumps(meta, indent=1) + "\n")
    print(phase, len(names), flush=True)


def snapshot():
    paths = [
        OLD / "base.npz",
        ROOT / "base.npz",
        ROOT / "base-sources.json",
        ROOT.parent / "book.npy",
        ROOT.parent / "assemblies/trained.json",
        ROOT.parent / "layout/weights.json",
        ROOT.parent / "pigments/swatches.json",
    ]
    return {str(p): digest(p) for p in paths}


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    removed()
    measure("base")
    before = snapshot()
    measure("lessons")
    after = snapshot()
    assert before == after
    (ROOT / "retention.json").write_text(
        json.dumps({"before": before, "after": after}, indent=1) + "\n"
    )
