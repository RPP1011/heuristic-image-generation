"""Audit the inherited sizing rule. Evaluation labels never enter the planner."""

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from affinity.generate import subject
from contours.generate import draw
from discovery.hidden import interval
from discovery.review import SET, tasks
from referents import generate

OUT = Path("run/framing")
FLOOR = 0.5 / 1024


def area(group):
    count = sum(p["opacity"] >= 16 for p in group["parts"])
    assert count > 0 and all(p["width"] == p["height"] == 4 for p in group["parts"])
    return count * 16 * group["width"] * group["height"] / (100**2 * 256**2)


def paired(word, seed):
    modes = generate.vocabulary()[word]
    choice, rng = draw(word, seed, 0, modes)
    # Exposure and tint only affect color.
    group, _, _ = subject(modes[choice], rng, True, 1, np.zeros(3))
    return area(group)


def compare(a, b):
    small, large = sorted((max(a, FLOOR), max(b, FLOOR)))
    return [small, large, float(np.log2(large / small)), int(large >= 4 * small)]


def programs():
    areas = {w: [paired(w, s) for s in SET["seeds"]] for w in SET["words"]}
    assert len(areas) == 64
    # Before loading any scoring records, verify the composition invariant
    # for both orders of occurrence in a chain covering all 64 words.
    words = SET["words"]
    for i, w in enumerate(words):
        other = words[(i + 1) % len(words)]
        for j, seed in enumerate(SET["seeds"]):
            z = generate.plan(f"{w} left of {other}", seed)
            assert [area(g) for g in z["groups"][1:]] == [areas[w][j], areas[other][j]]
    challenge = {}
    for key, (kind, terms, s) in tasks().items():
        if kind != "pair":
            continue
        a, _, b = terms
        z = generate.plan(" ".join(terms), s)
        x, y = (area(g) for g in z["groups"][1:])
        assert [x, y] == [paired(w, s) for w in (a, b)]
        pair = " ".join(sorted([a, b]))
        item = challenge.setdefault(
            pair, {"keys": [], "seed": s, "metrics": compare(x, y)}
        )
        assert item["metrics"] == compare(x, y) and item["seed"] == s
        item["keys"].append(key)
    assert len(challenge) == 100 and all(
        len(r["keys"]) == 2 for r in challenge.values()
    )
    return areas, challenge


def evaluate(areas, challenge, records):
    by = defaultdict(dict)
    for uid, name, count, *_ in records:
        if name in areas:
            assert name not in by[uid]
            by[uid][name] = count / 1024
    seen = set()
    counts = 0
    per_photo = []
    rows = {}
    for uid, actual in sorted(by.items()):
        estimates = []
        for a, b in itertools.combinations(sorted(actual), 2):
            seen.add(a + " " + b)
            counts += 1
            x, y = actual[a], actual[b]
            truth = compare(x, y)
            outcomes = []
            for u, v in zip(areas[a], areas[b], strict=True):
                order = np.sign(
                    (max(x, FLOOR) - max(y, FLOOR)) * (max(u, FLOOR) - max(v, FLOOR))
                )
                outcomes.append([*compare(u, v), float((1 + order) / 2)])
            estimates.append([*truth, *np.mean(outcomes, axis=0)])
        if estimates:
            rows[uid] = actual
            per_photo.append(np.mean(estimates, 0))
    values = np.stack(per_photo)
    return {
        "photos": len(rows),
        "eligible_mentions": sum(map(len, rows.values())),
        "terms": len(set().union(*(r.keys() for r in rows.values()))),
        "pair_observations": counts,
        "unique_pairs": len(seen),
        "common_pairs": sorted(seen.intersection(challenge)),
        "fields": ["small", "large", "absolute_log2_ratio", "at_least_fourfold"],
        "challenge": interval(np.array([r["metrics"] for r in challenge.values()])),
        "observations": interval(values[:, :4]),
        "generated_same_terms": interval(values[:, 4:8]),
        "generated_minus_observed": interval(values[:, 4:8] - values[:, :4]),
        "rank_agreement": interval(values[:, 8]),
    }, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    areas, challenge = programs()
    (OUT / "projected.json").write_text(
        json.dumps(
            {"seeds": SET["seeds"], "areas": areas, "pairs": challenge}, indent=1
        )
        + "\n"
    )
    records = json.loads((generate.ROOT / "matches.json").read_text())
    summary, rows = evaluate(areas, challenge, records)
    (OUT / "observations.json").write_text(json.dumps(rows, indent=1) + "\n")
    (OUT / "diagnosis.json").write_text(json.dumps(summary, indent=1) + "\n")
    for key, value in summary.items():
        print(key, value if key not in ["common_pairs", "fields"] else len(value))


if __name__ == "__main__":
    main()
