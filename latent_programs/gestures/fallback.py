"""Post hoc audit of which shapes exactly match a gesture-only fallback."""

import json
from collections import defaultdict
from unittest.mock import patch

import cv2
import numpy as np
import orjson

from contours.generate import draw
from contours.stage import CACHE as SPEECH
from contours.support import trace
from contours.timing import events
from discovery.hidden import interval
from discovery.review import tasks

from .choices import LABELS, hypotheses, slices
from .fit import path
from .generate import ROOT


def fallback(image, center, axes, r, prior):
    return prior


def diagnose():
    report = {}
    for phase, split in (("base", "fit"), ("lessons", "lessons")):
        rows = json.loads((ROOT / (phase + "-sources.json")).read_text())
        need = defaultdict(set)
        for word, groups in rows.items():
            for mode in groups:
                for uid in mode["sources"]:
                    need[uid].add(word)
        records = orjson.loads((SPEECH / (split + ".json")).read_bytes())
        used = {}
        with patch("gestures.choices.partition", fallback):
            for uid, words in need.items():
                for e in events(records[uid], words):
                    w = e[0]
                    real = np.load(path(uid, w))
                    xy, q = trace(e, "fit")
                    candidates = hypotheses(
                        np.zeros(real.shape + (3,), "uint8"), xy, slices(xy, q)
                    )
                    same = [
                        LABELS[j]
                        for j, p in enumerate(candidates)
                        if np.array_equal(real, p.astype("f"))
                    ]
                    used[uid, w] = same
        del records
        for w, groups in rows.items():
            report[w] = [[used[uid, w] for uid in m["sources"]] for m in groups]
        print(split, len(used), sum(bool(v) for v in used.values()), flush=True)
    counts = defaultdict(list)
    totals = []
    for _, terms, seed in tasks().values():
        for j, w in enumerate(terms[::2]):
            i, _ = draw(w, seed, terms[: 2 * j : 2].count(w), report[w])
            a = report[w][i]
            n = sum(map(bool, a))
            hits = [bool(a[0]), n >= 1, n >= 2, n == 3]
            totals.append(hits)
            counts[w].append(hits)
    assert len(totals) == 720
    result = {
        "fields": ["first", "any", "majority", "all"],
        "counts": np.sum(totals, axis=0).tolist(),
        "mean_by_term": interval(
            np.array([np.mean(v, axis=0) for v in counts.values()])
        ),
        "exact_matches": report,
    }
    (ROOT / "fallback.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result["counts"], result["mean_by_term"], flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    diagnose()
