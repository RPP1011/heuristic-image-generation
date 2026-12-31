"""Run on CUDA. No autograd. Cluster encoded groups, then express each center in child IDs."""

import numpy as np
import torch

from vocabulary import RUN, expand, quadrants


def norm(x):
    x = x - x.mean(-1, keepdim=True)
    return x / x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def project(x, book):
    """Find four child IDs in each normalized parent. Scale both coefficients by 48."""
    q = quadrants(x)
    offset = q.mean(-1, keepdims=True)
    ac = q - offset
    scores = (ac @ book.T) / book.shape[-1]
    amp, ids = scores.max(-1), scores.argmax(-1)
    return np.stack(
        [
            ids,
            (offset[..., 0] * 48 + 128).round().clip(0, 255),
            (amp * 48).round().clip(0, 255),
        ],
        -1,
    ).astype("uint8")


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def fit(train):
    rng = np.random.default_rng(2027)
    levels = [np.load(RUN / "book.npy")]
    archive = {}
    for j in range(1, 4):
        s = 4 << j
        book = levels[-1]
        n = 128 // s
        idx = rng.choice(
            len(train) * n * n, min(180000, len(train) * n * n), replace=False
        )
        y = tensor(train).mean(-1)
        raw = y.view(-1, n, s, n, s).permute(0, 1, 3, 2, 4).reshape(-1, s * s)[idx]
        raw = raw[raw.std(-1) > 4]
        # The clustering input is the previous vocabulary's representation of each group.
        data = torch.cat(
            [
                tensor(expand(book, project(a, book)))
                for a in np.array_split(norm(raw).cpu().numpy(), 16)
            ]
        )
        centers = data[rng.choice(len(data), 256, replace=False)]
        for _ in range(18):
            labels = (data @ centers.T).argmax(1)
            means = torch.zeros_like(centers).index_add_(0, labels, data)
            means = torch.where(means.norm(dim=1, keepdim=True) > 0, means, centers)
            rule = project(norm(means).cpu().numpy(), book)
            centers = tensor(expand(book, rule))
        archive[f"g{j}"] = rule
        levels.append(centers.cpu().numpy())
        print(
            "learned",
            s,
            len(data),
            "groups",
            len(np.unique(rule.reshape(256, -1), axis=0)),
            "distinct rules",
        )
    np.savez(RUN / "vocabulary.npz", **archive)


if __name__ == "__main__":
    fit(np.load("cache/evolve.npz")["x"])
