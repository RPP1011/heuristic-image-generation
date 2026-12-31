"""Evaluate frozen pair compositions. No training code reads this module."""

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from discovery.hidden import interval
from discovery.review import SET

from .diagnosis import FLOOR
from .generate import ROOT

FIELDS = [
    "larger_correct",
    "absolute_log2_error",
    "smaller",
    "larger",
    "absolute_log2_ratio",
    "fourfold",
]


def open_test():
    from contours.stage import narratives
    from knowledge.grounding import masks
    from referents.speech import cues

    doc = json.loads(Path("run/backdrops/split.json").read_text())
    ids = set(doc["test_ids"])
    assert (
        len(ids) == 2932
        and ids.isdisjoint(SET["train"])
        and all(ids.isdisjoint(x) for x in SET["lessons"].values())
    )
    records = narratives(ids)
    mentioned = {
        int(i): {event[0] for event, _ in cues(rows, set(SET["words"]))}
        for i, rows in sorted(records.items())
    }
    counts = defaultdict(dict)
    for uid, term, m in masks(
        {uid for uid, words in mentioned.items() if len(words) > 1}
    ):
        if term in mentioned[uid]:
            counts[str(uid)][term] = int(m.sum())
    return {
        "test": len(ids),
        "narrated": len(records),
        "at_least_two_mentions": sum(len(w) > 1 for w in mentioned.values()),
        "matched": {k: v for k, v in counts.items() if len(v) > 1},
    }


def measure(predicted, observed):
    a, b = np.maximum(FLOOR, predicted).transpose(2, 0, 1)
    x, y = np.maximum(FLOOR, observed)
    truth = np.log2(x / y)
    ratio = np.log2(a / b)
    values = [
        (1 + np.sign(truth * ratio)) * 0.5,
        abs(ratio - truth),
        np.minimum(a, b),
        np.maximum(a, b),
        abs(ratio),
        abs(ratio) >= 2,
    ]
    return np.stack(values, axis=-1).mean(0), [
        min(x, y),
        max(x, y),
        abs(truth),
        int(abs(truth) >= 2),
    ]


def score(data, predictions):
    models = predictions["methods"].tolist()
    lookup = {
        tuple(p): v
        for p, v in zip(
            predictions["pairs"].tolist(), predictions["areas"], strict=True
        )
    }
    assert len(lookup) == 2016
    overview = {k: v for k, v in data.items() if k != "matched"}
    seen = set()
    words = set()
    truth = []
    predictions = []
    count = 0
    for uid, values in sorted(data["matched"].items()):
        rows = []
        targets = []
        words.update(values)
        for a, b in itertools.combinations(sorted(values), 2):
            seen.add((a, b))
            x, y = measure(lookup[a, b], np.array([values[a], values[b]]) / 1024)
            rows.append(x)
            targets.append(y)
            count += 1
        predictions.append(np.mean(rows, axis=0))
        truth.append(np.mean(targets, axis=0))
    x = np.stack(predictions)
    assert np.isfinite(x).all()
    improvements = (x[:, [-1], :2] - x[:, :2, :2]) * [1, -1]
    effect = np.array(interval(improvements))
    return {
        **overview,
        "fields": FIELDS,
        "methods": models,
        "photos": len(x),
        "pair_observations": count,
        "unique_pairs": len(seen),
        "terms": len(words),
        "observed_fields": FIELDS[2:],
        "observed": interval(np.stack(truth)),
        "predictions": interval(x),
        "improvement_over_first_two": effect.tolist(),
        "pass": bool((effect[..., 1] > 0).all()),
    }


if __name__ == "__main__":
    with np.load(ROOT / "predictions.npz") as frozen:
        assert frozen["areas"].shape == (2016, 4, 3, 2)
        data = open_test()
        (ROOT / "test.json").write_text(
            json.dumps(data, indent=1, sort_keys=True) + "\n"
        )
        out = score(data, frozen)
        (ROOT / "results.json").write_text(json.dumps(out, indent=1) + "\n")
        print(
            out["photos"],
            out["pass"],
            np.array(out["predictions"])[:, :, 0],
            np.array(out["improvement_over_first_two"]),
        )
