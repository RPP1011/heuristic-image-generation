"""Learn scale using other narrations of the same word in the same scene."""

import json
from collections import defaultdict
from functools import lru_cache

import numpy as np
import orjson

from contours.stage import CACHE as SPEECH
from contours.support import trace
from quality.data import targets
from referents.speech import cues

from .data import ROOT
from .solve import Q

COLUMNS = [
    "word",
    "own",
    "major",
    "eccentricity",
    "center",
    "first",
    "priority",
    "duration",
    "after_relation",
    "other_content",
    "pause",
    "nearby",
    "neighbors",
]
METHODS = ["constant", "input", "word", "estimated"]


def describe(event, cue):
    # Unit square matches the area fraction used below.
    p, w = trace(event, "fit")
    center = w @ p
    d = p - center
    cov = (d * w[:, None]).T @ d
    radius = np.sqrt(np.trace(cov))
    major = np.sqrt(np.linalg.eigvalsh(cov)[1])
    s = np.log(max(0.018, radius))
    x, other = cue
    dist = np.linalg.norm(other[:, :2] - center, axis=1)
    return np.array(
        [
            s,
            np.log(max(0.018, major)),
            major / (radius + 0.01),
            np.linalg.norm(center - 0.5),
            *x[[1, 0, 3, 6, 12, 13]],
            min(0.5, dist.min(initial=0.5)),
            np.log1p(len(other)),
        ]
    )


def repeats(rows, words):
    if len(rows) < 2:
        return {}
    groups = defaultdict(list)
    for r in rows:
        for event, cue in cues([r], words):
            groups[event[0]].append(describe(event, cue))
    return {k: np.stack(v) for k, v in groups.items() if len(v) > 1}


def lessons_and_train(phase):
    spec = targets()
    base = phase == "fit"
    words = set(spec["words"] if base else spec["lessons"])
    data = orjson.loads((SPEECH / (phase + ".json")).read_bytes())
    allowed = defaultdict(set)
    if base:
        assert set(data) == set(spec["train"])
    else:
        for w, ids in spec["lessons"].items():
            assert len(ids) == 8
            for key in ids:
                allowed[key].add(w)
        assert set(data) == set(allowed)
    table = defaultdict(dict)
    groups = {}
    for key, rows in data.items():
        approved = words if base else allowed[key]
        for event, cue in cues(rows, approved):
            table[event[0]][key] = round(Q * describe(event, cue)[0])
        if base and (g := repeats(rows, approved)):
            groups[key] = g
    assert set(table) == words
    if not base:
        assert {w: set(d) for w, d in table.items()} == {
            w: set(v) for w, v in spec["lessons"].items()
        }
    p = ROOT / (phase + ".json")
    p.write_text(json.dumps(table, sort_keys=True, separators=(",", ":")) + "\n")
    print(phase, len(table), sum(map(len, table.values())), flush=True)
    return table, groups


def typical(table, word, exclude=None):
    a = table[word]
    n = len(a) - int(exclude in a)
    return (sum(a.values()) - a.get(exclude, 0)) / (Q * n)


def teachers(x):
    return (x[:, 0].sum() - x[:, 0]) / (len(x) - 1)


def train():
    ROOT.mkdir(exist_ok=True)
    table, groups = lessons_and_train("fit")
    samples = []
    units = []
    for uid, g in groups.items():
        for w, x in g.items():
            u = typical(table, w, uid)
            y = teachers(x)
            for row, t in zip(x, y, strict=True):
                samples.append([1 / (len(g) * len(x)), u, *row, t])
            units.append([uid, w, len(x)])
    weight, *rest = np.array(samples).T
    a = np.stack(rest, axis=1)
    weight /= weight.sum()
    center = weight @ a
    v = a - center
    assert len(center) == len(COLUMNS) + 1
    d = {
        "columns": COLUMNS,
        "photos": len(groups),
        "groups": len(units),
        "examples": len(samples),
        "mean": center.round(10).tolist(),
        "centered": ((v.T * weight) @ v).round(10).tolist(),
    }
    print(len(groups), len(units), len(samples), flush=True)
    (ROOT / "moments.json").write_text(json.dumps(d, separators=(",", ":")) + "\n")
    (ROOT / "training.json").write_text(json.dumps(units, separators=(",", ":")) + "\n")
    lessons_and_train("lessons")


@lru_cache(maxsize=3)
def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def predict(raw, word, phase, exclude=None, exchange=False):
    model = read("weights")
    table = read(phase)
    if exchange:
        keys = sorted(table)
        word = keys[(keys.index(word) + 1) % len(keys)]
    u = typical(table, word, exclude)
    y = (np.r_[u, raw] @ model["weights"] + model["intercept"]) / model["scale"]
    return np.array([model["constant"] / Q, raw[0], u, y])


if __name__ == "__main__":
    train()
