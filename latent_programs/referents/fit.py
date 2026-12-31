"""Fix the observations, then regroup by repeat mentions and visual agreement."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import orjson

from affinity.fit import fit_groups, pool
from affinity.generate import ROOT as MOTION
from contours.fit import group_views
from contours.fit import hashes as earlier_hashes
from contours.fit import view as observe
from contours.support import preview
from gestures.fixed import triples
from knowledge.fetch import digest
from quality.data import CACHE as PHOTOS

from . import fixed
from .data import CACHE, OUT
from .speech import cues
from .support import predict


def path(uid, word):
    return CACHE / "support" / f"{uid}-{word}.npy"


def view(record):
    uid, event = record
    return observe(record, lambda im, e: np.load(path(uid, event[0])))


def candidates(visits):
    return sorted(visits, key=lambda uid: (-visits[uid][0] - 6 * visits[uid][1], uid))[
        :64
    ]


def stage(item):
    cv2.setNumThreads(1)
    uid, words, phase = item
    rows = orjson.loads((CACHE / "speech" / (uid + ".json")).read_bytes())
    image = preview(cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy())
    results = {}
    for event, cue in cues(rows, words):
        word = event[0]
        region, contrast, mismatch = predict(image, event, cue, phase, training=True)
        np.save(path(uid, word), region)
        results[word] = [contrast, mismatch]
    assert words == set(results)
    return uid, results


def prepare(phase):
    visits = json.loads((OUT / (phase + "-mentions.json")).read_text())
    todo = defaultdict(set)
    for word, d in visits.items():
        old = {uid for g in triples()[word] for uid in g["sources"]}
        assert old <= d.keys()
        for uid in old | set(candidates(d)):
            todo[uid].add(word)
    results = defaultdict(dict)
    print(phase, len(todo), sum(map(len, todo.values())), flush=True)
    with ProcessPoolExecutor(max_workers=3) as workers:
        for i, (uid, d) in enumerate(
            workers.map(
                stage, [(k, v, phase) for k, v in sorted(todo.items())], chunksize=4
            )
        ):
            for w, row in d.items():
                results[w][uid] = visits[w][uid] + row
            if (i + 1) % 250 == 0:
                print(phase, i + 1, flush=True)
    (OUT / (phase + "-scores.json")).write_text(
        json.dumps(results, sort_keys=True, indent=1) + "\n"
    )
    return results


def mode_view(w, uid, values):
    # Only word and original event priority are read by view with cached support.
    return view((uid, (w, values[0])))


def same(item):
    cv2.setNumThreads(1)
    w, records = item

    @lru_cache(maxsize=20)
    def get(uid):
        return mode_view(w, uid, records[uid])

    groups = []
    for m in triples()[w]:
        batch = pool(
            [
                (get(uid), flip)
                for uid, flip in zip(m["sources"], m["mirror"], strict=True)
            ]
        )
        assert all(batch[-1][k] == m[k] for k in ("sources", "mirror"))
        groups.append(batch)
    return w, groups


def regroup(item):
    cv2.setNumThreads(1)
    word, records = item
    sample = []
    for uid in candidates(records):
        v = mode_view(word, uid, records[uid])
        priority, repeat, contrast, gap = records[uid]
        # Retain the existing contour quality terms and soften raw priority.
        v.score += float(
            -0.39 * priority + 2.25 * repeat + 1.32 * contrast - 0.58 * gap
        )
        assert np.isfinite(v.score)
        sample.append(v)
    return word, [pool(g) for g in group_views(sample)]


def snapshot():
    hashes = earlier_hashes()
    hashes.pop("run/contours/base.npz")
    for p in [
        MOTION / "weights.json",
        OUT / "weights.json",
        OUT / "fit-evidence.npz",
        OUT / "base.npz",
        fixed.ROOT / "base.npz",
    ]:
        hashes[str(p)] = digest(p)
    return hashes


def run():
    (CACHE / "support").mkdir(parents=True, exist_ok=True)
    fixed.ROOT.mkdir(exist_ok=True, parents=True)
    for phase, name in [("fit", "base"), ("lessons", "lessons")]:
        records = prepare(phase)
        fit_groups(records, name, fixed.ROOT, same)
        fit_groups(records, name, OUT, regroup)
        if phase == "fit":
            before = snapshot()
    assert before == snapshot()
    (OUT / "retention.json").write_text(
        json.dumps({"before": before, "after": snapshot()}, indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
