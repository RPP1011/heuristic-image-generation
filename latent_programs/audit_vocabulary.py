"""Inspect real uses and repeat the evaluation with 20% fewer bits."""

import json
from collections import defaultdict

import numpy as np
import torch

from codec import normalize
from fit_vocabulary import tensor
from measure_vocabulary import BUDGET, allocate, enlarge
from revise import grid
from vocabulary import RUN, books, expand


def patches(x, ids, layers, choices, ranks, examples):
    active = torch.ones_like(choices[-1], dtype=torch.bool)
    for j in range(3, -1, -1):
        s = 4 << j
        q = layers[j][1]
        take = active & (choices[j] > 0) & (q[..., 4] > 0)
        records = torch.cat([take.nonzero(), q[take][:, 3:5]], 1).cpu().numpy()
        for b, y, z, k, gain in records:
            if k not in ranks[j]:
                continue
            name = f"g{j}_{k}"
            hits = examples[name]
            if len(hits) >= 4 or ids[b] in hits:
                continue
            hits[ids[b]] = x[b, y * s : (y + 1) * s, z * s : (z + 1) * s]
        active = (
            (active & (choices[j] < 0)).repeat_interleave(2, 1).repeat_interleave(2, 2)
        )


def run():
    data = np.load("cache/evolve.npz")
    y, ids = data["y"], data["ids"]
    choices = json.loads((RUN / "evolution.json").read_text())["usage"]["g3"]
    ranks = [
        set(np.argsort(-np.array(row[:256]), kind="stable")[:10]) for row in choices
    ]
    examples = defaultdict(dict)
    libs = books()
    levels = list(map(tensor, libs))
    resized = [levels[0]] + [enlarge(libs[0], j) for j in range(1, 4)]
    arc = np.load(RUN / "revision3.npz")
    revised = [libs[0]]
    for j in range(1, 4):
        revised.append(expand(revised[-1], arc[f"g{j}"]))
    final = list(map(tensor, revised))
    extra = tensor(normalize(arc["residual"]))
    results = defaultdict(list)
    for i in range(0, len(y), 192):
        x = tensor(y[i : i + 192])
        raw = grid(x, levels, None)
        _, _, select = allocate(raw, BUDGET - 15)
        patches(y[i : i + 192], ids[i : i + 192], raw, select, ranks, examples)
        for name, layers, charge in [
            ("g3", raw, 15),
            ("resize", grid(x, resized, None), 0),
            ("resize_second", grid(x, resized, extra), 7),
            ("r3", grid(x, final, extra), 22),
        ]:
            rate, err, _ = allocate(layers, int(0.8 * BUDGET) - charge)
            results[name].append(torch.stack([rate, err], 1).cpu().numpy())
    np.savez_compressed(
        "patches.npz",
        **{k: np.stack(list(v.values())) for k, v in examples.items()},
        **{k + "_ids": np.array(list(v)) for k, v in examples.items()},
    )
    np.savez_compressed(
        RUN / "reduced_scores.npz", **{k: np.vstack(v) for k, v in results.items()}
    )
    print("finished", len(examples))


if __name__ == "__main__":
    run()
