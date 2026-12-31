"""Pool noun and action rules with a more specific rule as observations accumulate."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from actions.evaluate import key, paired_delta
from actions.fit import source
from actions.rules import learn, locate
from codec import heldout

CONTEXT = Path("run/action_context.json")


def names(row):
    verb = key(row)
    return [verb, row["object"], verb + "/" + row["object"]]


def train(rows):
    groups = defaultdict(list)
    for row in rows:
        for name in names(row):
            groups[name].append(row)
    rules = {}
    for name, items in sorted(groups.items()):
        rule = learn(items)
        rule["photos"] = len({r["image"] for r in items})
        rules[name] = rule
    return {"rules": rules, "prior": 24, "fallback": learn(rows)}


def weights(index, verb, noun):
    """Blend verb and noun equally, then shrink a pair rule by photo support."""
    rules = index["rules"]
    parents = [n for n in (verb, noun) if n in rules]
    pair = verb + "/" + noun
    if not parents:
        return {"fallback": 1.0}
    n = rules.get(pair, {}).get("photos", 0)
    strength = n / (n + index["prior"])
    mix = {k: (1 - strength) / len(parents) for k in parents}
    if n:
        mix[pair] = strength
    return mix


def predict(index, verb, noun, landmarks):
    parts = []
    center = np.zeros(2)
    size = 0.0
    for name, amount in weights(index, verb, noun).items():
        rule = index["rules"].get(name, index["fallback"])
        xy = locate(rule, landmarks)
        center += amount * xy
        size += amount * np.log(max(0.001, rule["scale"]))
        parts.append(
            {
                "context": name,
                "weight": amount,
                "count": rule["n"],
                "anchor": rule["anchor"] if rule["anchor"] in landmarks else "box",
                "gain": rule["gain"] if rule["anchor"] in landmarks else 0,
                "landmark": np.asarray(
                    landmarks.get(rule["anchor"], [0.0, 0.0])
                ).tolist(),
                "offset": rule["offset"]
                if rule["anchor"] in landmarks
                else rule["center"],
                "scale": rule["scale"],
                "center": xy.tolist(),
            }
        )
    return center, float(np.exp(size)), parts


def fold(r):
    # All roles of this exact verb and noun stay together.
    return hashlib.sha256((r["action"] + "/" + r["object"]).encode()).digest()[0] % 4


def assess(index, rows):
    results = []
    for row in rows:
        verb, noun, pair = names(row)
        target = row["center"]
        f = row["features"]
        estimate, _, _ = predict(index, verb, noun, f)
        result = {
            "image": row["image"],
            "actor": row["actor"],
            "target": row["target"],
            "action": verb,
            "object": noun,
            "support": index["rules"].get(pair, {}).get("photos", 0),
            "both_parents": all(k in index["rules"] for k in (verb, noun)),
            "combined": float(np.linalg.norm(target - estimate)),
        }
        for k, label in ((verb, "verb"), (noun, "noun")):
            rule = index["rules"].get(k, index["fallback"])
            result[label] = float(np.linalg.norm(target - locate(rule, f)))
        results.append(result)
    return results


def metrics(items):
    return {
        "links": len(items),
        "images": len({r["image"] for r in items}),
        "mean": {
            k: float(np.mean([r[k] for r in items]))
            for k in ("verb", "noun", "combined")
        },
        "minus_noun": paired_delta(items, "combined", "noun"),
        "minus_verb": paired_delta(items, "combined", "verb"),
    }


def main():
    rows, _, _ = source()
    fit = [r for r in rows if not heldout(r["image"])]
    dev = [r for r in rows if heldout(r["image"])]
    index = train(fit)
    CONTEXT.write_text(json.dumps(index, indent=2) + "\n")
    standard = assess(index, dev)
    unseen = []
    for i in range(4):
        subset = [r for r in fit if fold(r) != i]
        queries = [r for r in dev if fold(r) == i]
        assert not {(r["action"], r["object"]) for r in subset} & {
            (r["action"], r["object"]) for r in queries
        }
        unseen.extend(assess(train(subset), queries))
        print("pair fold", i, len(queries))
    assert len(standard) == len(unseen) and not any(r["support"] for r in unseen)
    stats = {
        "same_dev": metrics(standard),
        "withheld_pairs": metrics(unseen),
        "withheld_pairs_known_parents": metrics(
            [r for r in unseen if r["both_parents"]]
        ),
    }
    print(json.dumps(stats))
    Path("run/context_diagnostics.json").write_text(json.dumps(stats, indent=2) + "\n")
    Path("cache/actions/context_errors.json").write_text(
        json.dumps({"standard": standard, "unseen": unseen})
    )


if __name__ == "__main__":
    main()
