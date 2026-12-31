"""Separate annotation-level diagnostics on held-out V-COCO training photographs."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from actions.fit import INDEX, source
from actions.pose import pose_error
from actions.rules import learn, locate
from codec import heldout


def key(row):
    return row["action"] + "/" + row["role"]


def paired_delta(rows, a, b):
    """Photo-cluster bootstrap for the difference between link-weighted means."""
    photos = defaultdict(list)
    for r in rows:
        if a in r and b in r:
            photos[r["image"]].append(r[a] - r[b])
    totals = np.array([sum(v) for v in photos.values()])
    counts = np.array([len(v) for v in photos.values()])
    ids = np.random.default_rng(719).integers(len(photos), size=(4000, len(photos)))
    samples = totals[ids].sum(1) / counts[ids].sum(1)
    return {
        "photos": len(photos),
        "delta": float(totals.sum() / counts.sum()),
        "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def summarize(rows):
    result = {"n": len(rows)}
    for name in (
        "box",
        "noun",
        "noun_pose",
        "action",
        "action_pose",
        "paired_pose",
        "other_pose",
    ):
        values = [r[name] for r in rows if name in r]
        if values:
            result[name] = {
                "n": len(values),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
            }
    return result


def assess(rows, index):
    fit = [r for r in rows if not heldout(r["image"])]
    valid = [r for r in rows if heldout(r["image"])]
    train_ids = {r["image"] for r in fit}
    dev_ids = {r["image"] for r in valid}
    assert not train_ids & dev_ids
    assert {r["image"] for r in index["library"].values()} <= train_ids
    groups = defaultdict(list)
    for r in fit:
        groups[r["object"]].append(r)
    nouns = {name: learn(v) for name, v in groups.items()}
    global_center = np.median([r["center"] for r in fit], axis=0)
    actor_verbs = defaultdict(set)
    for r in fit:
        actor_verbs[str(r["actor"])].add(r["action"])
    poses = {k: np.array(v["pose"]) for k, v in index["library"].items()}
    rng = np.random.default_rng(772)
    results = []
    for r in valid:
        name = key(r)
        out = {
            "image": r["image"],
            "actor": r["actor"],
            "target": r["target"],
            "noun_label": r["object"],
            "rule": name,
        }
        rule = index["actions"][name]
        noun = nouns.get(r["object"], {"center": global_center, "anchor": "box"})
        claims = {
            "box": np.zeros(2),
            "noun": noun["center"],
            "noun_pose": locate(noun, r["features"]),
            "action": rule["center"],
            "action_pose": locate(rule, r["features"]),
        }
        for label, center in claims.items():
            out[label] = float(np.linalg.norm(r["center"] - center))
        # Same number of candidates on both sides. Control actors can have
        # multiple labels but none may have this verb in a linked training row.
        own = rule["actors"]
        pool = sorted(k for k in poses if r["action"] not in actor_verbs[k])
        if own and len(pool) >= len(own):
            control = rng.choice(pool, len(own), replace=False)
            matched, other = (
                pose_error(r["pose"], np.array([poses[k] for k in bank]))[0].min()
                for bank in (own, control)
            )
            if np.isfinite(matched) and np.isfinite(other):
                out.update(paired_pose=float(matched), other_pose=float(other))
        results.append(out)
    by_action = defaultdict(list)
    for r in results:
        by_action[r["rule"]].append(r)
    return {
        "train_images": len(train_ids),
        "heldout_images": len(dev_ids),
        "train_links": len(fit),
        "heldout_links": len(valid),
        "heldout_distinct_actors": len({r["actor"] for r in valid}),
        "overall": summarize(results),
        "paired_differences": {
            a + "_minus_" + b: paired_delta(results, a, b)
            for a, b in [
                ("action_pose", "action"),
                ("action_pose", "noun_pose"),
                ("paired_pose", "other_pose"),
            ]
        },
        "actions": {name: summarize(v) for name, v in sorted(by_action.items())},
    }, results


if __name__ == "__main__":
    rows, _, _ = source()
    index = json.loads(INDEX.read_text())
    stats, results = assess(rows, index)
    print(json.dumps({k: v for k, v in stats.items() if k != "actions"}, indent=2))
    Path("run/action_diagnostics.json").write_text(json.dumps(stats, indent=2) + "\n")
    Path("cache/actions/errors.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in results)
    )
