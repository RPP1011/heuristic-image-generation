"""Score the previously specified layer interventions, including both orders of every pair."""

from collections import defaultdict

import numpy as np

from discovery.hidden import interval
from discovery.review import tasks

from .data import ROOT
from .decode import LAYERS, NAMES, WORDS
from .features import BASE
from .score import write


def ranks(raw, target):
    score = raw[..., target, None]
    other = np.delete(raw, target, axis=-1)
    lead = (other > score).sum(-1)
    tied = 1 + (other == score).sum(-1)
    top = [np.clip((k - lead) / tied, 0, 1) for k in [1, 5]]
    relative = ((score > other).sum(-1) + 0.5 * (tied - 1)) / other.shape[-1]
    return np.stack([relative, *top], -1)


def assignment(a, b, i, j):
    delta = (a[..., i] + b[..., j]) - (a[..., j] + b[..., i])
    return (0.5 + 0.5 * np.sign(delta))[..., None]


def summarize(items, metrics):
    values = np.stack([np.mean(group, axis=0) for _, group in sorted(items.items())])
    return {
        "metrics": metrics,
        "methods": list(NAMES),
        "layers": LAYERS,
        "units": len(values),
        "images": sum(map(len, items.values())),
        "means": interval(values),
        "full_minus_setting": interval(values[:, :, 0] - values[:, :, 1]),
        "subjects_minus_permuted": interval(values[:, :, 2] - values[:, :, 3]),
        "versus_previous": interval(values[:, 1:] - values[:, [0]]),
    }


def evaluate():
    with np.load(ROOT / "decoded.npz") as f:
        assert f["classes"].tolist() == WORDS and f["layers"].tolist() == LAYERS
        assert f["methods"].tolist() == list(NAMES)
        lookup = {
            (k, int(j)): v
            for k, j, v in zip(f["keys"], f["roles"], f["values"], strict=True)
        }
        assert len(lookup) == 720 and np.isfinite(f["values"]).all()
    singles = defaultdict(list)
    pairs = defaultdict(list)
    for key, (kind, terms, seed) in tasks().items():
        a = lookup[key, 0]
        i = WORDS.index(terms[0])
        if kind == "pair":
            j = WORDS.index(terms[2])
            assert i != j
            pairs[seed].append(assignment(a, lookup[key, 1], i, j))
        else:
            singles[i].append(ranks(a, i))
    assert len(singles) == 80 and all(len(v) == 4 for v in singles.values())
    assert len(pairs) == 100 and all(len(v) == 2 for v in pairs.values())
    results = {}
    for name, members in [
        ("all", range(len(WORDS))),
        ("base", range(BASE)),
        ("lessons", range(BASE, len(WORDS))),
    ]:
        results[name] = summarize(
            {k: singles[k] for k in members}, ["relative_rank", "top1", "top5"]
        )
    results["pairs"] = summarize(pairs, ["assignment"])
    return results


if __name__ == "__main__":
    out = evaluate()
    for name, r in out.items():
        print(name, np.round(100 * np.asarray(r["means"])[..., 0], 2))
        print(
            "Full - setting",
            np.round(100 * np.asarray(r["full_minus_setting"])[:, 0], 2),
        )
        print(
            "Subjects - shuffled",
            np.round(100 * np.asarray(r["subjects_minus_permuted"])[:, 0], 2),
        )
    write("readout", out)
