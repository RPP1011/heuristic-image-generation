"""Exploratory evaluation of grounding before the renderer. No fitting."""

import json
from collections import defaultdict

import numpy as np
import orjson

from contours.support import trace
from contours.timing import events
from discovery.hidden import interval
from knowledge.grounding import masks

from .data import CACHE, OUT

FIELDS = [
    "median_pointer_inside",
    "any_stroke_point_inside",
    "fraction_of_stroke_weight_inside",
    "zero_iou",
    "iou_under_tenth",
    "iou_at_least_half",
    "iou",
    "precision",
    "recall",
]


def hits(event, truth):
    p, w = trace(event, "fit")
    x, y = (p * 32).astype(int).T
    a, b = event[2]
    return [int(truth[b, a]), int(truth[y, x].any()), float(truth[y, x] @ w)]


def main():
    data = orjson.loads((CACHE / "test.json").read_bytes())
    matches = json.loads((OUT / "matches.json").read_text())
    expected = {(i, w): scores[-1] for i, w, scores in matches}
    queries = defaultdict(set)
    for uid, w in expected:
        queries[uid].add(w)
    groups = defaultdict(lambda: defaultdict(list))
    rows = []
    for uid, word, truth in masks(set(queries)):
        key = uid, word
        if key not in expected:
            continue
        (event,) = events(data[str(uid)], {word})
        probe = hits(event, truth)
        iou, precision, recall, _ = expected[key]
        row = probe + [
            int(iou == 0),
            int(iou < 0.1),
            int(iou >= 0.5),
            iou,
            precision,
            recall,
        ]
        rows.append([uid, word, row])
        for name in [
            "all",
            "stroke_hits" if probe[1] else "stroke_misses",
            "mostly_inside" if probe[2] >= 0.5 else "mostly_outside",
        ]:
            groups[name][uid].append(row)
    assert len(rows) == len(expected) == len(matches)
    result = {"fields": FIELDS, "groups": {}}
    for name, group in groups.items():
        means = np.stack([np.mean(g, axis=0) for g in group.values()])
        n = sum(map(len, group.values()))
        result["groups"][name] = {
            "photos": len(group),
            "occurrences": n,
            "summary": interval(means),
        }
        print(name, n, len(group), means.mean(0).round(4))
    (OUT / "diagnostic.json").write_text(json.dumps(result, indent=1) + "\n")
    (OUT / "pointers.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
