"""An independent linear least-squares benchmark. No vocabulary or discrete IDs."""

import numpy as np
import torch

from fit_predict import patches, reduce, repeat
from fit_vocabulary import tensor
from predict import RUN, SEEDS, visible


def pair(x, s, t):
    if t < 5:
        seen = torch.as_tensor(visible(s, t), device=x.device)
        context = x[:, seen]
        offset = context.mean(1, keepdim=True)
        return context - offset, x[:, ~seen], offset
    d = 2 if t == 5 else 4
    context = reduce(x, s, d)
    return context - context.mean(1, keepdim=True), x, repeat(context, s, d)


def run():
    data = np.load("cache/evolve.npz")
    train = tensor(data["x"]).mean(-1)
    val = tensor(data["y"]).mean(-1)
    rng = np.random.default_rng(SEEDS[0])
    stats = []
    for j in (1, 2, 3):
        s = 4 << j
        raw = patches(train, s)
        eligible = torch.where(raw.std(1) > 4)[0].cpu().numpy()
        x = raw[rng.choice(eligible, 32768, replace=False)]
        y = patches(val, s)
        scores = []
        for t in range(7):
            a, b, c = pair(x, s, t)
            gram = a.T @ a
            gram.diagonal().add_(gram.diagonal().mean() * 0.01)
            w = torch.linalg.solve(gram, a.T @ (b - c))
            a, b, c = pair(y, s, t)
            err = ((c + a @ w).clip(0, 255) - b).square().mean(1)
            scores.append(err.view(len(val), -1).mean(1))
        stats.append(torch.stack([sum(scores[:4]) / 4, *scores[4:]], 1))
    results = torch.stack(stats, 1).cpu().numpy()
    print(np.sqrt(results.mean((0, 1))))
    np.savez_compressed(RUN / "predict_linear.npz", linear=results)


if __name__ == "__main__":
    run()
