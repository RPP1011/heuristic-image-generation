"""Exploratory frozen diagnostics, independent of fitting."""

import json

import numpy as np

from .generate import ROOT, decode, plan
from .reader import CACHE, Reader, retrieval, summary


def diagnose_reader():
    words = json.loads((ROOT / "prompts.json").read_text())["words"]
    pairs = json.loads((ROOT / "prompts.json").read_text())["pairs"]
    images = np.load(CACHE / "drawings.npz")["aligned"]
    reader = Reader(words)
    center = np.zeros((192, 192), bool)
    center[28:-28, 28:-28] = True
    results = {}
    arrays = {}
    for label, mask in [("inside", center), ("outside", ~center)]:
        drawn = np.where(mask[None, :, :, None], images, 128)
        a = reader.score(drawn).reshape(-1, len(words), len(words))
        arrays[label] = a
        results[label] = {k: summary(v) for k, v in retrieval(a).items()}
    assignment = []
    for j, row in enumerate(pairs):
        a, b, _ = row["prompts"]
        orig, invert = [decode(plan(q, 23, aligned=True, blend=True)) for q in (a, b)]
        if j % 2:
            orig, invert = [m.transpose(1, 0, 2) for m in (orig, invert)]
        crops = [v[48:144, x : x + 96] for v in (orig, invert) for x in (0, 96)]
        if j % 2:
            crops = [v.transpose(1, 0, 2) for v in crops]
        left, right, swapped_left, swapped_right = reader.score(crops)
        u, v = words.index(a.split()[0]), words.index(a.split()[-1])
        margin = (left - right) - (swapped_left - swapped_right)
        assignment.append(float(margin[u] > margin[v]) + 0.5 * (margin[u] == margin[v]))
    results["blended_swap_assignment"] = summary(assignment)
    results["novel_blended_swap_assignment"] = summary(
        [
            s
            for s, p in zip(assignment, pairs, strict=True)
            if p["train_shared_sources"] == 0
        ]
    )
    results["blended_per_pair"] = assignment
    np.savez_compressed(ROOT / "regions.npz", **arrays)
    (ROOT / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")


def marginal():
    from concepts.evaluate import intervals

    from .data import load
    from .relations import observations

    with np.load(ROOT / "relations.npz") as f:
        w = dict(f)
    report = {}
    for split in ("validation", "external"):
        d = observations(load(split), w["words"])
        loss = {}
        for name in ("local", "edge", "part", "full", "reverse"):
            chunks = []
            for q in np.array_split(np.arange(len(d["y"])), 1 + len(d["y"]) // 2048):
                ll = np.log(w["base"])[None] + w["local"][d["local"][q]]
                if name == "edge":
                    ll += w["edge"][d["edge"][q]]
                if name in ("part", "full", "reverse"):
                    links = w["part"][d["part"][q]]
                    if name == "reverse":
                        links = links.reshape(-1, 8, 64)[:, ::-1].reshape(-1, 512)
                    ll += links
                if name == "full":
                    ll += w["word"][d["word"][q]]
                p = np.exp(ll)
                p /= p.sum(1, keepdims=True)
                y = d["y"][q]
                i = np.arange(len(q))
                joint = p[i, y]
                matrix = p.reshape(-1, 8, 64)
                chunks.append(
                    -np.log2(
                        np.stack(
                            [
                                joint,
                                matrix.sum(2)[i, y // 64],
                                matrix.sum(1)[i, y % 64],
                            ],
                            1,
                        )
                    )
                )
            loss[name] = np.concatenate(chunks)
        delta = {
            k + "_" + t: (v - loss["part"])[:, j]
            for j, t in enumerate(("joint", "offset", "type"))
            for k, v in loss.items()
            if k != "part"
        }
        report[split] = intervals(delta, d["unit"], d["word"])
    (ROOT / "marginal.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    marginal()
    diagnose_reader()
