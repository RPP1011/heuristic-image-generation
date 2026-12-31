"""Audit each eligible term, retaining a median correct and incorrect decision."""

import json
from collections import defaultdict

import numpy as np

from .data import CACHE
from .evaluate import verify
from .features import SLICES
from .model import OUT, Learner


def decisions(split, words, m):
    with np.load(CACHE / f"{split}.npz") as t:
        src, xy, x = t["source"], t["xy"], t["x"]
        idx = defaultdict(list)
        for i, w in enumerate(t["word"]):
            if w in words:
                idx[w].append(i)
    examples = {}
    for w, rows in idx.items():
        f = m.compile(w)
        contributions = x[rows].astype(np.float32) * f / 127
        scores = contributions.sum(1)
        examples[w] = {}
        for name, mask in [
            ("correct", scores > 0),
            ("incorrect", scores < 0),
            ("tie", scores == 0),
        ]:
            indices = np.flatnonzero(mask)
            if not len(indices):
                continue
            j = indices[np.argsort(scores[indices], kind="stable")[len(indices) // 2]]
            i = rows[j]
            frame, y, x1, Y, X = map(int, xy[i])
            effect = {
                label: round(float(contributions[j, s].sum()), 7)
                for label, s in SLICES.items()
            }
            examples[w][name] = {
                "source": src[i],
                "frame": frame,
                "first": [x1, y],
                "second": [X, Y],
                "effects": effect,
                "probability": round(float(1 / (1 + np.exp(-2 * float(scores[j])))), 7),
            }
    return examples


def main():
    verify()
    m = Learner()
    types = defaultdict(set)
    with (OUT / "terms.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["noun"] and row["initial"] >= 8:
                types[row["domain"]].add(row["word"])
    examples = {split: decisions(split, words, m) for split, words in types.items()}
    (OUT / "traces.json").write_text(
        json.dumps(examples, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print({k: len(d) for k, d in examples.items()})


if __name__ == "__main__":
    main()
