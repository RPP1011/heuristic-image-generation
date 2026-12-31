"""Seal every noun prediction before importing category masks."""

from pathlib import Path

import numpy as np

from discovery.freeze import digest
from discovery.review import SET

from .data import ROOT
from .joint import likelihood, prior, vocabulary


def forecast():
    source = Path("cache/knowledge/coco39.npz")
    assert digest(source) == SET["coco"]
    with np.load(source) as f:
        ids = f["ids"].astype(str)
        assert len(ids) == 2931 and not set(ids) & set(SET["train"])
        obs = f["grids"][..., :3].astype(float)

    # Match outer four pixels with two rows/columns of the 16 by 16
    # context estimate. Use only the outer half of each descriptor block.
    def border(s):
        a = s.copy()
        d = len(s) // 8
        a[d:-d, d:-d] = np.nan
        n = 2 * d
        blocks = a.reshape(4, n, 4, n, 3).transpose(0, 2, 1, 3, 4)
        samples = blocks[np.maximum(*np.abs(np.indices((4, 4)) - 1.5)) > 1]
        return np.nanmean(samples, axis=(1, 2))

    x = np.stack([border(s) for s in obs])
    methods = [
        "prior",
        "matched",
        "rolled",
        "prior_light",
        "matched_light",
        "rolled_light",
    ]
    vocab = vocabulary()
    terms = sorted(vocab)
    y = []
    for w in terms:
        modes = vocab[w]
        ctx = np.stack([border(s * (31 / 255)) for _, _, s in modes])
        color = np.stack([p[..., 1:4][p[..., 7] >= 16].mean(0) for p, _, _ in modes])
        p = prior(len(modes))
        raw = likelihood(x, ctx)
        weights = np.stack([np.ones_like(raw), raw, np.roll(raw, 1, axis=1)]) * p
        weights /= weights.sum(2, keepdims=True)
        diff = 0.25 * (x.mean(1)[None] - weights @ ctx.mean(1))
        pred = weights @ color
        y.append(np.concatenate([pred, pred + diff]).clip(0, 31))
    np.savez_compressed(
        ROOT / "predictions.npz",
        ids=ids,
        terms=terms,
        methods=methods,
        rgb=np.rint(np.stack(y) * 256).astype("u2"),
        source=SET["coco"],
    )
    print(len(terms), len(ids), methods)


if __name__ == "__main__":
    forecast()
