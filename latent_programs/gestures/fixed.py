"""Change the estimated support and preserve the old triples, order and flips."""

import json
from functools import lru_cache

import cv2

from affinity.generate import ROOT as PREVIOUS
from affinity.generate import compose, read_vocabulary
from quality.generate import main

from .generate import ROOT as STUDY

ROOT = STUDY / "fixed"


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    return compose(prompt, seed, read_vocabulary(ROOT, lessons), corrected)


@lru_cache(maxsize=1)
def triples():
    return {
        word: rows
        for phase in ["base", "lessons"]
        for word, rows in json.loads(
            (PREVIOUS / (phase + "-sources.json")).read_text()
        ).items()
    }


def match(item):
    from affinity.fit import pool

    from .fit import path, view

    cv2.setNumThreads(1)
    word, rows = item
    source_map = dict(rows)

    @lru_cache(maxsize=20)
    def get(uid):
        assert path(uid, word).is_file()
        return view((uid, source_map[uid]))

    batches = []
    for anchor in triples()[word]:
        obs = [
            (get(uid), flip)
            for uid, flip in zip(anchor["sources"], anchor["mirror"], strict=True)
        ]
        params, ctx, ids, meta = pool(obs)
        for field in ["sources", "mirror"]:
            assert meta[field] == anchor[field]
        batches.append((params, ctx, ids, meta))
    return word, batches


def train():
    import hashlib

    from affinity.fit import fit

    from .fit import hashes

    ROOT.mkdir(exist_ok=True, parents=True)

    def snapshot():
        d = hashes()
        d[str(ROOT / "base.npz")] = hashlib.sha256(
            (ROOT / "base.npz").read_bytes()
        ).hexdigest()
        return d

    fit("fit", "base", ROOT, match)
    before = snapshot()
    fit("lessons", "lessons", ROOT, match)
    assert before == snapshot()
    (ROOT / "retention.json").write_text(
        json.dumps({"before": before, "after": snapshot()}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main(plan)
