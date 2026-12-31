"""Two-word assignment from the frozen responses, with gestures used only to score."""

import itertools
import json
from collections import defaultdict

import numpy as np
import orjson

from contours.support import trace
from discovery.hidden import interval
from quality.data import targets
from referents.speech import cues

from .data import CACHE, ROOT
from .response import METHODS


def assign(a, b, pa, pb):
    # Take the difference of word responses first to preserve exact ties.
    d = a.astype("d") - b
    gap = d.reshape(3, -1) @ (pa - pb)
    return ((np.sign(gap) + 1) / 2).tolist()


def summary(rows, lessons):
    table = {}
    for group in ("original", "any_lesson", "both_lessons"):
        by_photo = defaultdict(list)
        terms = set()
        for uid, a, b, record in rows:
            n = int(a in lessons) + int(b in lessons)
            if {"original": n == 0, "any_lesson": n >= 1, "both_lessons": n == 2}[
                group
            ]:
                by_photo[uid].append(record)
                terms.update([a, b])
        result = {
            "terms": sorted(terms),
            "photos": len(by_photo),
            "pairs": sum(map(len, by_photo.values())),
        }
        if by_photo:
            x = np.stack([np.mean(r, axis=0) for r in by_photo.values()])
            result.update(means=interval(x), difference=interval(x[:, [-1]] - x[:, :2]))
        table[group] = result
    return {"methods": METHODS[1:], "panels": table}


def run():
    data = orjson.loads((CACHE / "test.json").read_bytes())
    spec = targets()
    lessons = set(spec["lessons"])
    words = set(spec["words"]) | lessons
    with np.load(ROOT / "proposals.npz") as pred:
        responses = {
            (uid, w): v
            for uid, w, v in zip(pred["ids"], pred["names"], pred["heat"], strict=True)
        }
    rows = []
    total = 0
    for uid, records in data.items():
        areas = {}
        for event, _ in cues(records, words):
            points, weight = trace(event, "fit")
            x, y = (points * 32).astype(int).T
            areas[event[0]] = np.bincount(y * 32 + x, weights=weight, minlength=1024)
            total += 1
        for a, b in itertools.combinations(sorted(areas), 2):
            scores = assign(responses[uid, a], responses[uid, b], areas[a], areas[b])
            assert scores[0] == 0.5
            rows.append([uid, a, b, scores])
    assert total == len(responses)
    report = summary(rows, lessons)
    (ROOT / "points.json").write_text(json.dumps(report, indent=1) + "\n")
    (ROOT / "pairs.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    for k, v in report["panels"].items():
        print(
            k,
            v["photos"],
            v["pairs"],
            len(lessons & set(v["terms"])),
            np.round(v.get("means", []), 4),
        )


if __name__ == "__main__":
    run()
