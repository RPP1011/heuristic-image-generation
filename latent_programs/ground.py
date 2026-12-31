"""Ground words with matched within-narration controls. No supplied object classes."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from codec import color_code, dc, heldout
from program import tokens

CACHE = Path("cache")


def records():
    for path in sorted(CACHE.glob("ln*.jsonl")):
        for line in path.open():
            i, points = json.loads(line)
            yield (
                i,
                [
                    (w, min(31, int(32 * y)), min(31, int(32 * x)))
                    for t, x, y in points
                    for w in tokens(t)
                ],
            )


def evaluate():
    ids = []
    grid = []
    for path in sorted(CACHE.glob("coco*.npz")):
        with np.load(path) as f:
            ids.extend(f["id"])
            for x in np.array_split(f["x"], 12):
                c = color_code(dc(x)) // 8
                grid.append(c[..., 0] * 16 + c[..., 1] * 4 + c[..., 2])
    grid = np.concatenate(grid)
    idx = {i: j for j, i in enumerate(ids)}
    assert len(idx) == 117266
    test = heldout(ids)
    counts = Counter(
        w for i, row in records() if i in idx and not test[idx[i]] for w, _, _ in row
    )
    words = sorted(w for w, n in counts.items() if n >= 100)
    lookup = dict(zip(words, range(len(words))))
    hist = np.zeros((len(words), 2, 2, 64), np.int32)
    queries = []
    rng = np.random.default_rng(170)
    for i, row in records():
        if len(row) < 2 or i not in idx:
            continue
        j = idx[i]
        shift = rng.integers(1, len(row))
        for t, (w, y, x) in enumerate(row):
            if w not in lookup:
                continue
            k = lookup[w]
            _, r, c = row[(t + shift) % len(row)]
            p, q = (y // 4) * 8 + x // 4, (r // 4) * 8 + c // 4
            a, b = grid[j, y, x], grid[j, r, c]
            if test[j]:
                queries.append((k, p, q, a, b))
            else:
                hist[k, 0, 0, p] += 1
                hist[k, 0, 1, q] += 1
                hist[k, 1, 0, a] += 1
                hist[k, 1, 1, b] += 1
    weight = np.log((hist[:, :, 0] + 5) / (hist[:, :, 1] + 5))
    k, p, q, a, b = np.asarray(queries).T
    pos = weight[k, 0, p] - weight[k, 0, q]
    col = weight[k, 1, a] - weight[k, 1, b]

    def acc(score):
        return float((np.sign(score).mean() + 1) / 2)

    scores = {
        "train": int(hist[:, 0, 0].sum()),
        "test": len(k),
        "vocabulary": len(words),
        "position": acc(pos),
        "color": acc(col),
        "combined": acc(pos + col),
    }
    print(scores)
    Path("run/ground.json").write_text(json.dumps(scores, indent=2) + "\n")
    np.savez_compressed(
        "run/ground.npz",
        names=words,
        weight=weight.astype("f"),
        examples=hist[:, 0, 0].sum(1),
    )


if __name__ == "__main__":
    evaluate()
