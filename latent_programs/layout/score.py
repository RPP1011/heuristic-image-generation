"""Frozen predictive distributions on the same two words and a relation."""

import itertools
import json
from collections import Counter, defaultdict

import numpy as np

from discovery.hidden import interval

from .data import ROOT
from .place import MODES
from .predict import RELS

FIELDS = [
    "ratio_crps",
    "centroid_energy",
    "joint_energy",
    "larger_correct",
    "ratio_mae",
    "absolute_log2_ratio",
    "fourfold",
    "mean_separation",
    "smaller",
    "larger",
]


def observe():
    from knowledge.grounding import masks

    words = json.loads((ROOT / "mentions.json").read_text())
    eligible = {int(i): w for i, w in words.items() if len(w) >= 2}
    records = defaultdict(dict)
    for uid, w, m in masks(set(eligible)):
        if w in eligible[uid]:
            y, x = np.nonzero(m)
            records[str(uid)][w] = [
                float(m.mean()),
                float((x.mean() + 0.5) / 32),
                float((y.mean() + 0.5) / 32),
            ]
    return {
        "narrated": len(words),
        "multiple_terms": len(eligible),
        "matched": {k: v for k, v in records.items() if len(v) > 1},
    }


def energy(x, y):
    # Four draws, methods, coordinates. The self distances belong in the
    # empirical distribution score even when there is no variation.
    first = np.linalg.norm(x - y, axis=-1).mean(0)
    second = np.linalg.norm(x[:, None] - x[None, :], axis=-1).mean((0, 1))
    return first - 0.5 * second


def relation(obs):
    dx, dy = obs[0, 1:] - obs[1, 1:]
    if dx == dy == 0:
        return None
    if abs(dx) >= abs(dy):
        return "left of" if dx < 0 else "right of"
    return "above" if dy < 0 else "below"


def metrics(draws, target):
    area = np.maximum(draws[..., 0], 0.5 / 1024)
    truth = np.maximum(target[:, 0], 0.5 / 1024)
    ratio = np.log2(area[..., 0] / area[..., 1])
    expected = np.log2(truth[0] / truth[1])
    r = energy(ratio[..., None], expected)
    xy = draws[..., 1:].reshape((*area.shape[:2], 4))
    pos = target[:, 1:].reshape(4)
    c = energy(xy, pos)
    joint = energy(
        np.concatenate((xy, np.sqrt(area)), axis=2), np.r_[pos, np.sqrt(truth)]
    )
    separation = np.linalg.norm(xy[..., :2] - xy[..., 2:], axis=-1)
    values = [
        r,
        c,
        joint,
        ((1 + np.sign(expected * ratio)) / 2).mean(0),
        abs(ratio - expected).mean(0),
        abs(ratio).mean(0),
        (abs(ratio) >= 2).mean(0),
        separation.mean(0),
        area.min(-1).mean(0),
        area.max(-1).mean(0),
    ]
    actual = [
        abs(expected),
        int(abs(expected) >= 2),
        np.linalg.norm(pos[:2] - pos[2:]),
        min(truth),
        max(truth),
    ]
    return np.stack(values, axis=1), actual


def summary(rows):
    obs, truth = [], []
    for cases in rows.values():
        obs.append(np.mean([v[0] for v in cases], axis=0))
        truth.append(np.mean([v[1] for v in cases], axis=0))
    x = np.stack(obs)
    assert np.isfinite(x).all()
    # All columns are oriented as control minus joint except accuracy.
    direction = np.ones(len(FIELDS))
    direction[3] = -1
    delta = interval((x[:, :-1] - x[:, [-1]]) * direction)
    return {
        "photos": len(x),
        "pairs": sum(map(len, rows.values())),
        "observed": interval(np.stack(truth)),
        "means": interval(x),
        "difference": delta,
        "ratio_and_centroid_vs_prior": bool(delta[0][0][1] > 0 and delta[0][1][1] > 0),
        "joint_vs_shuffled": bool(delta[2][2][1] > 0),
    }


def evaluate(data, frozen):
    assert tuple(frozen["methods"]) == MODES and tuple(frozen["relations"]) == RELS
    lookup = {
        tuple(p): v
        for p, v in zip(frozen["pairs"].tolist(), frozen["values"], strict=True)
    }
    seen = set(map(tuple, json.loads((ROOT / "terms.json").read_text())["seen"]))
    all_rows = defaultdict(list)
    new_rows = defaultdict(list)
    omitted = 0
    terms = set()
    unique = set()
    directions = Counter()
    for uid, items in sorted(data["matched"].items()):
        for pair in itertools.combinations(sorted(items), 2):
            target = np.array([items[w] for w in pair])
            rel = relation(target)
            if rel is None:
                omitted += 1
                continue
            unique.add(pair)
            terms.update(pair)
            directions[rel] += 1
            values = metrics(lookup[pair][:, RELS.index(rel)], target)
            all_rows[uid].append(values)
            if pair not in seen:
                new_rows[uid].append(values)
    return {
        "terms": len(terms),
        "distinct_pairs": len(unique),
        "distinct_unseen": len(unique - seen),
        "coincident": omitted,
        "directions": dict(directions),
        "fields": FIELDS,
        "observed_fields": FIELDS[5:],
        "methods": MODES,
        "all": summary(all_rows),
        "unseen": summary(new_rows),
    }


if __name__ == "__main__":
    with np.load(ROOT / "predictions.npz") as table:
        assert table["values"].shape == (2016, 4, 4, 4, 2, 3)
        records = observe()
        (ROOT / "test.json").write_text(
            json.dumps(records, indent=1, sort_keys=True) + "\n"
        )
        results = evaluate(records, table)
        (ROOT / "scores.json").write_text(json.dumps(results, indent=1) + "\n")
        for key in ("all", "unseen"):
            v = results[key]
            print(
                key,
                v["photos"],
                v["pairs"],
                np.round(v["means"], 4)[:, :, 0],
                np.round(v["difference"], 5)[:, :3, :],
                flush=True,
            )
