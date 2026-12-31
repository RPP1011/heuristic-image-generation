"""After fitting, measure held-out association with captions and object names."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from codec import heldout
from regions.fit import ARCHIVE
from regions.lvis import read_data
from regions.sources import ZIP
from scenery.discover import KINDS
from scenery.extract import ROOT
from scenery.words import probe


def association(group, test, labels):
    """One regularized frequency estimate per class and visual group."""
    prior = labels[~test].mean(0)
    probs = []
    for j in range(24):
        subset = labels[(group == j) & ~test]
        probs.append((subset.sum(0) + 20 * prior) / (len(subset) + 20))
    return np.array(probs), prior


def bits(truth, prior, prob):
    def cost(p):
        return -np.log2(np.maximum(np.where(truth, p, 1 - p), 1.0e-10))

    return cost(prior) - cost(prob)


def paired(delta):
    rng = np.random.default_rng(788)
    intervals = np.mean(rng.choice(delta, (2500, len(delta))), axis=1)
    return {
        "mean": float(delta.mean()),
        "interval": np.percentile(intervals, [2.5, 97.5]).tolist(),
    }


def main():
    assignments = dict(np.load(ROOT / "assignments.npz"))
    ids = assignments["ids"]
    test = heldout(ids)
    positions = {int(i): j for j, i in enumerate(ids)}
    caps = defaultdict(list)
    for a in read_data(ZIP, ARCHIVE, "annotations/captions_train2017.json")[
        "annotations"
    ]:
        if a["image_id"] in positions:
            caps[a["image_id"]].append(a["caption"])
    data = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    names = {c["id"]: c["name"] for c in data["categories"]}
    ordered = sorted(names.values())
    col = {k: ordered.index(name) for k, name in names.items()}
    labels = np.zeros((len(ids), len(names)), bool)
    for a in data["annotations"]:
        if a["image_id"] in positions:
            labels[positions[a["image_id"]], col[a["category_id"]]] = True
    del data
    report = {}
    evidence = {}
    for name in (*KINDS, "shuffled"):
        group = assignments["spatial" if name == "shuffled" else name].copy()
        if name == "shuffled":
            group[test] = assignments[name][test]
        train_ids = {int(i): int(k) for i, k in zip(ids[~test], group[~test])}
        test_ids = {int(i): int(k) for i, k in zip(ids[test], group[test])}
        words = probe(train_ids, test_ids, caps)
        prob, prior = association(group, test, labels)
        info = bits(labels[test], prior, prob[group[test]])
        evidence[name] = info.sum(1)
        report[name] = {
            "captions": words,
            "label_bits": paired(evidence[name]),
            "by_label": dict(zip(ordered, info.mean(0).tolist())),
        }
        print(
            name,
            words["train_n"],
            words["test_n"],
            words["rate"],
            words["enrichment"],
            report[name]["label_bits"],
            flush=True,
        )
    report["comparisons"] = {
        k: paired(evidence["spatial"] - evidence[k])
        for k in ("shuffled", "color", "texture", "bag")
    }
    print(report["comparisons"])
    Path("run/context_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        "run/visual_groups.npz",
        **{k: v for k, v in assignments.items() if k != "motifs"},
    )


if __name__ == "__main__":
    main()
