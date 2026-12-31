"""Separate naming evidence from the word-dependent contour estimates."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import orjson

from contours.support import trace
from discovery.hidden import interval
from discovery.review import SET
from referents.speech import cues

from .data import ROOT, SPLITS
from .evidence import Bank
from .features import describe
from .score import ASSIGN, assignments, matches


def disk(shape, point):
    y, x = np.indices(shape)
    a, b = point * shape[::-1]
    return (x + 0.5 - a) ** 2 + (y + 0.5 - b) ** 2 <= (0.2 * min(shape)) ** 2


def calculate(split):
    cv2.setNumThreads(1)
    bank = Bank()
    folder = Path("cache", split)
    with np.load(ROOT / (split + ".npz")) as f:
        arrays = {k: f[k] for k in ["ids", "words", "actual", "swap", "terms"]}
    groups = defaultdict(list)
    for j, k in enumerate(arrays["ids"]):
        groups[str(k)].append(j)
    uids = sorted([uid for uid, v in groups.items() if len(v) >= 2], key=int)
    shifted = dict(zip(uids, uids[1:] + uids[:1], strict=True))
    data = orjson.loads((folder / "test.json").read_bytes())
    votes = np.full((2, len(arrays["ids"]), len(bank.words), 3), np.nan, "f")
    positions = {}
    for uid in uids:
        indices = groups[uid]
        target = {str(arrays["words"][i]): i for i in indices}
        xy = {}
        for event, _ in cues(data[uid], set(bank.words)):
            pts, weights = trace(event, "fit")
            xy[event[0]] = np.average(pts, axis=0, weights=weights)
        assert xy.keys() == target.keys()
        positions[uid] = [shifted[uid], {w: p.tolist() for w, p in xy.items()}]
        cols = np.unique(np.r_[arrays["actual"][indices], arrays["swap"][indices]])
        words = arrays["terms"][cols].tolist()
        for t, photo in enumerate([uid, shifted[uid]]):
            rgb = cv2.imread(str(folder / (photo + ".png")))[:, :, ::-1].copy()
            for w, point in xy.items():
                _, a, b = describe(rgb, disk(rgb.shape[:2], point))
                votes[t, target[w], cols] = bank.votes(photo, words, a, b)
    tables = [matches(dict(arrays, votes=v)) for v in votes]
    assert tables[0].keys() == tables[1].keys()
    panels = [assignments(t) for t in tables]
    result = {
        "real": panels[0],
        "displaced": panels[1],
        "methods": ASSIGN,
        "panels": {},
    }
    lessons = set(SET["lessons"])
    for group, numbers in [
        ("all", {0, 1, 2}),
        ("original", {0}),
        ("any_lesson", {1, 2}),
        ("two_lessons", {2}),
    ]:
        differences = []
        for uid in tables[0]:
            scores = []
            for (a, b, v), (c, d, u) in zip(
                tables[0][uid], tables[1][uid], strict=True
            ):
                assert (a, b) == (c, d)
                if sum(w in lessons for w in (a, b)) in numbers:
                    scores.append(v[2] - u[2])
            if scores:
                differences.append(np.mean(scores))
        assert len(differences) == panels[0][group]["photos"]
        if differences:
            delta = interval(np.array(differences))
            result["panels"][group] = {
                "gain": delta,
                "passed": panels[0][group]["passed"] and delta[1] > 0,
            }
    (ROOT / (split + "-points.json")).write_text(json.dumps(result, indent=1) + "\n")
    (ROOT / (split + "-points-units.json")).write_text(
        json.dumps({"sources": positions, "pairs": tables}, separators=(",", ":"))
        + "\n"
    )
    return split, len(uids)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as workers:
        print(list(workers.map(calculate, SPLITS)))
