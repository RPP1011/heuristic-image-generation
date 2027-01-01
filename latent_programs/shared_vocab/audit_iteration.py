"""Compare feedback passes on the same photos, with separate integer replay."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .accuracy import matched_ids

STAGES = ("initial", "neighbors", "verified")


def assignments(detections):
    return [len(detections), sorted(matched_ids(detections, "box_and_mask"))]


def compare(initial, revisions, mode):
    """Unchanged photos stay in the denominator. Check every changed baseline."""
    if revisions.keys() - initial.keys():
        raise ValueError("Revision outside the audit")
    rows = {}
    for i, baseline in initial.items():
        if i not in revisions:
            rows[i] = [baseline] * 3
            continue
        steps = [revisions[i][key][mode] for key in STAGES]
        if steps[0] != baseline:
            raise ValueError(f"Stale initial measurement for photo {i}")
        for n, hits in steps:
            if n < len(hits) or len(set(hits)) != len(hits):
                raise ValueError(f"Invalid one-to-one result for photo {i}")
        rows[i] = steps
    return rows


def summarize(rows, ids):
    def count(j):
        return {
            "labels": sum(rows[i][j][0] for i in ids),
            "matched": sum(len(rows[i][j][1]) for i in ids),
        }

    def delta(j, k):
        def added(a, b):
            return [
                [i, label]
                for i in ids
                for label in sorted(set(rows[i][a][1]) - set(rows[i][b][1]))
            ]

        return {"gains": added(k, j), "losses": added(j, k)}

    return {
        "photos": len(ids),
        "initial": count(0),
        "neighbors": count(1),
        "verified": count(2),
        "sibling": delta(0, 1),
        "outlines": delta(1, 2),
        "total": delta(0, 2),
    }


def paired(changes, ids):
    """Bootstrap photos with their complete gain and loss counts together."""
    new = Counter(i for i, _ in changes["gains"])
    old = Counter(i for i, _ in changes["losses"])
    a = np.array([new[i] - old[i] for i in ids])
    rng = np.random.default_rng(2718)
    samples = np.concatenate(
        [rng.choice(a, (500, len(a)), replace=True).sum(1) for _ in range(20)]
    )
    return {
        "positive": int((a > 0).sum()),
        "negative": int((a < 0).sum()),
        "tied": int((a == 0).sum()),
        "net": int(a.sum()),
        "percentile95": np.percentile(samples, [2.5, 97.5]).tolist(),
        "min": int(a.min()),
        "max": int(a.max()),
    }


def audit(folder, splits):
    def load(name):
        result = {}
        with (folder / name).open() as stream:
            for row in map(json.loads, stream):
                if row["id"] in result:
                    raise ValueError(f"Duplicate photo in {name}")
                result[row["id"]] = row
        return result

    revised = load("revisions.jsonl")
    direct = load("errors.jsonl")
    saved = load("replay_errors.jsonl")
    ids = [i for group in splits.values() for i in group]
    if (
        len(set(ids)) != len(ids)
        or set(ids) != direct.keys()
        or direct.keys() != saved.keys()
    ):
        raise ValueError("Photo inventories differ")
    summary, stats = {}, {}
    for mode, name in enumerate(("direct", "json")):
        baseline = {
            i: assignments(
                saved[i]["automatic_quantized"]
                if mode
                else direct[i]["after"]["detections"]
            )
            for i in ids
        }
        rows = compare(baseline, revised, mode)
        groups = dict(all=ids, **splits, no_name=[i for i in ids if not baseline[i][0]])
        summary[name] = {key: summarize(rows, group) for key, group in groups.items()}
        stats[name] = {
            key: paired(summary[name]["all"][key], ids)
            for key in ("total", "sibling", "outlines")
        }
    return summary, stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("splits", type=Path)
    args = cli.parse_args()
    summary, stats = audit(args.folder, json.loads(args.splits.read_bytes()))
    print(json.dumps({"feedback": summary, "paired_photos": stats}, indent=2))
