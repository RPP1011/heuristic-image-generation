"""Matched visual prediction probes, including two unseen observation geometries."""

from collections import defaultdict

import numpy as np
import torch

from fit_predict import match, patches, reduce, repeat
from fit_vocabulary import tensor
from measure_vocabulary import BUDGET, allocate, enlarge, options
from predict import ARMS, SEEDS, library, visible
from vocabulary import RUN


def assess(x, b, s):
    errors = []
    counts = []
    for corner in range(5):
        v = torch.as_tensor(visible(s, corner), device=x.device)
        obs = x[:, v]
        target = x[:, ~v]
        if b is None:
            out = obs.mean(1, keepdim=True)
        else:
            k, g, c = match(obs, b[:, v])
            out = c[:, None] + g[:, None] * b[:, ~v][k]
            counts.append(torch.bincount(k[obs.std(1) > 4], minlength=256))
        errors.append((out.clip(0, 255) - target).square().mean(1))
    scores = [torch.stack(errors[:4]).mean(0), errors[4]]
    for d in (2, 4):
        obs = reduce(x, s, d)
        if b is None:
            out = torch.nn.functional.interpolate(
                obs.view(-1, 1, s // d, s // d),
                scale_factor=d,
                mode="bilinear",
                align_corners=False,
            ).flatten(1)
        else:
            small = reduce(b, s, d)
            k, g, _ = match(obs, small)
            detail = b - repeat(small, s, d)
            out = repeat(obs, s, d) + g[:, None] * detail[k]
            counts.append(torch.bincount(k[obs.std(1) > 4], minlength=256))
        scores.append((out.clip(0, 255) - x).square().mean(1))
    if counts:
        counts = torch.stack([sum(counts[:4]), *counts[4:]])
    return torch.stack(scores, 1), counts


def run(y, seed):
    models = {arm: list(map(tensor, library(arm, seed))) for arm in ARMS}
    if seed == SEEDS[0]:
        base = np.load(RUN / "book.npy")
        models["resize"] = [tensor(base)] + [enlarge(base, j) for j in range(1, 4)]
        models["simple"] = [None] * 4
    stats = defaultdict(list)
    hist = defaultdict(int)
    for i in range(0, len(y), 128):
        rgb = tensor(y[i : i + 128])
        x = rgb.mean(-1)
        base_layer = options(rgb, models["recon"][0], 0)
        for name, levels in models.items():
            layers = [base_layer]
            records = []
            for j in range(1, 4):
                s = 4 << j
                a = patches(x, s)
                sq, counts = assess(a, levels[j], s)
                records.append(sq.view(len(x), -1, 4).mean(1))
                if name != "simple":
                    hist[f"{name}_{j}"] += counts
                    layers.append(options(rgb, levels[j], j))
            if name != "simple":
                rate, err, _ = allocate(
                    layers, BUDGET - (0 if name == "resize" else 15)
                )
                records.append(torch.stack([err / (3 * 128 * 128), rate], 1))
            stats[name].append(torch.cat(records, 1).cpu().numpy())
        if i % 1280 == 0:
            print("evaluated", seed, i + len(x), flush=True)
    np.savez_compressed(
        RUN / f"predict_scores_{seed}.npz",
        **{k: np.vstack(v) for k, v in stats.items()},
    )
    np.savez_compressed(
        RUN / f"predict_use_{seed}.npz", **{k: v.cpu().numpy() for k, v in hist.items()}
    )
    for k, v in stats.items():
        scores = np.vstack(v).mean(0, dtype=float)
        print(
            seed,
            k,
            np.sqrt(scores[:12].reshape(3, 4).mean(0)),
            10 * np.log10(255**2 / scores[12]) if len(scores) > 12 else "",
        )


if __name__ == "__main__":
    data = np.load("cache/evolve.npz")
    y = data["y"]
    # Only a local teaching aid. No patches from validation go back to the fit.
    crops = {}
    for s in (8, 16, 32):
        a = patches(tensor(y[:96]).mean(-1), s).view(96, -1, s * s)
        crops[str(s)] = a[:, (128 // s) ** 2 // 2 + 64 // s].cpu().numpy()
    np.savez_compressed("cache/predict_examples.npz", ids=data["ids"][:96], **crops)
    np.save("cache/check_ids.npy", data["ids"])
    for seed in SEEDS:
        run(y, seed)
