"""Test the decoded codes directly. Do not run the locator on its own output."""

import json

import numpy as np

from knowledge.study import nouns

from .data import CACHE
from .decode import project, quantized
from .evaluate import filters, intervals, means, permute, verify
from .index import photos
from .model import OUT, Learner


def templates(learner):
    bank = filters(learner, learner.total, ["full"])["full"]
    directions = project(bank)
    # The texture prior samples pattern IDs independently of the word.
    # Test only the four quantities that the projection actually writes.
    scale = np.array([31, 31, 31, 15], np.float32)
    positive = quantized(directions, 2.5)
    negative = quantized(directions, -2.5)
    contrast = (positive.astype(np.float32) - negative) / scale
    return contrast[:, 12:21, 12:21].reshape(len(bank), 81, 4)


def probes(y, x, images, rows):
    yy, xx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    i = y.astype(int)[:, None] + yy
    j = x.astype(int)[:, None] + xx
    valid = (i >= 0) & (i < 32) & (j >= 0) & (j < 32)
    return images[rows[:, None], i.clip(0, 31), j.clip(0, 31)], valid


def compare(first, second, mask, signal, permuted):
    d = (first.astype(np.float32) - second) * mask[:, :, None]
    d /= np.array([31, 31, 31, 15], np.float32)

    def dot(a, b):
        return np.einsum("nij,nij->n", a, b)

    center = (d[:, 40] * signal[:, 40]).sum(1)
    pooled = (d.sum(1) * (signal * mask[:, :, None]).sum(1)).sum(1) / mask.sum(1)
    return np.stack([dot(d, signal), center, pooled, dot(d, permuted)], 1)


def evaluate(split, learner, bank, images):
    keys, grids = zip(*sorted(images.items()))
    ids = {w: i for i, w in enumerate(keys)}
    arrays = np.stack(grids)[:, :, :, [0, 1, 2, 4]]
    shuffle = permute(learner.total)
    lex = nouns()
    with np.load(CACHE / (split + ".npz")) as data:
        src = data["source"]
        words = data["word"]
        xy = data["xy"]
    idx = np.array([learner.lookup.get(w, -1) for w in words])
    good = (
        (idx >= 0) & (learner.initial.n[idx] >= 8) & np.array([w in lex for w in words])
    )
    src, words, idx, xy = src[good], words[good], idx[good], xy[good]
    rows = np.array([ids[s.split("/")[1]] for s in src])
    results = []
    for j in range(0, len(src), 1024):
        take = slice(j, j + 1024)
        _, y, x, v, u = xy[take].T
        a, m = probes(y, x, arrays, rows[take])
        b, n = probes(v, u, arrays, rows[take])
        results.append(compare(a, b, m & n, bank[idx[take]], bank[shuffle[idx[take]]]))
    scores = np.concatenate(results)
    correct = 0.5 + 0.5 * np.sign(scores)
    labels = ["decoded", "center", "pooled", "shuffled"]
    types, wid = np.unique(words, return_inverse=True)
    return {
        "types": len(types),
        "pairs": len(src),
        "sources": len(set(src)),
        "accuracy": dict(zip(labels, means(correct, wid).mean(0).tolist())),
        "gain": intervals(
            {
                "chance": correct[:, 0] - 0.5,
                **{labels[i]: correct[:, 0] - correct[:, i] for i in (1, 2, 3)},
            },
            src,
            words,
        ),
    }


def main():
    inputs, _ = verify()
    m = Learner()
    bank = templates(m)
    val = photos(True, {"book": inputs["validation"]["files"]["book"]})
    with np.load(CACHE / "open.npz") as d:
        remote = dict(zip(d["ids"], d["grids"], strict=True))
    results = {}
    for name, grids in [("validation", val), ("external", remote)]:
        results[name] = evaluate(name, m, bank, grids)
        print(name, results[name], flush=True)
    (OUT / "fidelity.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
