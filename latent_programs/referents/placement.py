"""Evaluation of learned directional placement in scene coordinates only."""

import json
from collections import Counter, defaultdict

import cv2
import numpy as np

from discovery.geometry import matrix
from discovery.hidden import interval
from discovery.review import REVERSE, tasks

from . import fixed, generate

DIRECTIONS = {"left of": (-1, 0), "right of": (1, 0), "above": (0, -1), "below": (0, 1)}


def centers(group):
    xy = np.array([[c["x"], c["y"]] for c in group["parts"] if c["opacity"] >= 16])
    transform = matrix(group)
    return xy @ transform[:2, :2].T + transform[:2, 2]


def analyze(program, relation):
    groups = program["groups"][1:]
    a, b = map(centers, groups)
    out = sum(int(((x < 0) | (x >= program["side"])).any(1).sum()) for x in (a, b))
    delta = a.mean(0) - b.mean(0)
    direction = np.array(DIRECTIONS[relation])
    dist = float(delta @ direction)
    across = float(abs(delta @ direction[::-1]))
    return [int(dist > 0), int(dist < 0), dist, across, out, len(a) + len(b)]


def run(model):
    by = defaultdict(list)
    groups = Counter()
    for key, (kind, terms, seed) in tasks().items():
        if kind == "pair":
            a, r, b = terms
            by[tuple(sorted([a, b]))].append((key, a, r, b, seed))
            groups[r] += 1
    assert len(by) == 100 and set(groups.values()) == {50}
    rows = {}
    summaries = []
    for pair in by.values():
        first, second = pair
        assert (
            first[1] == second[1]
            and first[3:] == second[3:]
            and REVERSE[first[2]] == second[2]
        )
        normalized = []
        for key, a, r, b, seed in pair:
            z = model.plan(f"{a} {r} {b}", seed)
            rows[key] = analyze(z, r)
            for g in z["groups"][1:]:
                g.pop("x")
                g.pop("y")
            normalized.append(z)
        summaries.append(
            [
                float(normalized[0] == normalized[1]),
                *np.mean([rows[p[0]] for p in pair], axis=0).tolist(),
            ]
        )
    result = {
        "directions": groups,
        "fields": [
            "requested",
            "reversed",
            "separation_px",
            "transverse_px",
            "outside",
            "total",
        ],
        "rows": rows,
        "same_except_xy": int(sum(x[0] for x in summaries)),
        "intervals": interval(np.array(summaries)[:, 1:]),
    }
    (model.ROOT / "placement.json").write_text(json.dumps(result, indent=1) + "\n")
    print(
        model.ROOT,
        result["same_except_xy"],
        result["intervals"],
        sum(x[4] > 0 for x in rows.values()),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for model in (fixed, generate):
        run(model)
