"""Transparent group lookups and masked prediction on top of the frozen PR #1 decoder."""

from pathlib import Path

import numpy as np

from codec import rgb
from program import attend, combine, features

ROOT = Path(__file__).resolve().parent
RADII = (1, 2, 4)
NAMES = ("original", "gain", "mid", "wide", "square1", "square2", "square4")
PLACE = np.array([4096, 256, 16, 1])


def members(q, r):
    """Corners of the square containing each q. The r bit determines membership."""
    base = np.asarray(q, dtype=np.int32) & ~(33 * r)
    return base[..., None] + np.array([0, r, 32 * r, 33 * r])


def square_vote(prior, ids, gains, q, group, table, r):
    # Marginalize the missing slot BEFORE constructing its key. Neither the full
    # group membership nor the true target ID may be used for prediction.
    cells = members(q, r)
    mask = cells == q[..., None]
    index = np.arange(len(ids))[:, None, None]
    observed = np.where(mask, 0, cells)
    family = np.where(mask, 0, group[ids[index, observed]])
    start = family @ PLACE
    stride = mask.astype(int) @ PLACE
    counts = table[start[..., None] + stride[..., None] * np.arange(16)]
    enough = np.all(mask | (gains[index, cells] > 0), axis=-1)
    marginal = table.reshape(16, 16, 16, 16)
    expected = np.stack(
        [marginal.sum(tuple(k for k in range(4) if k != slot)) for slot in range(4)]
    )
    expected = expected / expected.sum(-1, keepdims=True)
    base = expected[mask.argmax(-1)]
    lift = (counts + 32 * base) / (base * (counts.sum(-1, keepdims=True) + 32))
    score = prior * lift[..., group]
    return np.where(enough[..., None], score / score.sum(-1, keepdims=True), prior)


def predictors(codes, q, prior, group, tables, temperature=0.64, explain=False):
    """Return normalized distributions with shape [heads,batch,queries,256]."""
    n = len(codes)
    ids = codes[..., 3].reshape(n, -1)
    gains = codes[..., 4].reshape(n, -1)
    color = rgb(codes[..., :3])
    ctx, key = features(color)
    local = prior[ctx.reshape(n, -1)[np.arange(n)[:, None], q]]
    key = key.reshape(n, -1, 6)
    votes, weights = attend(key, ids, gains, q, temperature)
    baseline = combine(local, votes, 0.4)
    # Hand-written rule: a neighboring edge continues with the same signed shape.
    # Use the three other cells of a 2x2 tile, ignoring inactive neighbors.
    cells = members(q, 1)
    batch = np.arange(n)[:, None, None]
    valid = (cells != q[..., None]) & (gains[batch, cells] > 0)
    copies = np.zeros_like(local)
    np.add.at(
        copies,
        (batch, np.arange(q.shape[1])[None, :, None], ids[batch, cells]),
        valid.astype(float),
    )
    copies /= np.maximum(copies.sum(-1, keepdims=True), 1)
    hand = combine(local, copies, 0.25)
    heads = [baseline]
    maps = [weights] if explain else []
    # Matching strength is visible. Add symmetric luminance slopes at two larger spans.
    keys = np.concatenate((key, gains[..., None] / np.float32(2.5)), axis=-1)
    gray = color.mean(-1)
    for r in RADII:
        if r > 1:
            p = np.pad(gray, ((0, 0), (r, r), (r, r)), mode="edge")
            dx = p[:, r:-r, 2 * r :] - p[:, r:-r, : -2 * r]
            dy = p[:, 2 * r :, r:-r] - p[:, : -2 * r, r:-r]
            keys = np.concatenate(
                (keys, np.stack([dx, dy], -1).reshape(n, -1, 2) / 75), -1
            )
        v, w = attend(keys, ids, gains, q, temperature)
        heads.append(combine(local, v, 1.0))
        if explain:
            maps.append(w)
    for r, table in zip(RADII, tables, strict=False):
        heads.append(square_vote(local, ids, gains, q, group, table, r))
    return local, hand, np.array(heads), maps


def replace_group(code, row, col, r, patterns, contrast=None):
    """Write a group of four concrete patterns on the selected support only."""
    if r not in RADII or not (0 <= row < 32 and 0 <= col < 32):
        raise ValueError("Invalid cell or radius")
    cells = members(row * 32 + col, r)
    out = code.copy()
    ids = np.asarray(patterns)
    if (
        ids.shape != (4,)
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any((ids < 0) | (ids > 255))
    ):
        raise ValueError("Expected four pattern IDs")
    out.reshape(-1, 5)[cells, 3] = ids
    if contrast is not None:
        if not isinstance(contrast, int) or not 0 <= contrast < 16:
            raise ValueError("Invalid contrast")
        out.reshape(-1, 5)[cells, 4] = contrast
    return out


class Compositions:
    def __init__(self, model, folder=ROOT / "run"):
        self.model = model
        with np.load(Path(folder) / "groups.npz") as f:
            self.group, self.tables, self.weights, self.centers = (
                f[k] for k in ("group", "tables", "weights", "centers")
            )

    def inspect(self, code, row, col):
        if not (0 <= row < 32 and 0 <= col < 32):
            raise ValueError("Coordinates must be in 0..31")
        q = np.array([[row * 32 + col]])
        local, hand, heads, maps = predictors(
            code[None], q, self.model.prior, self.group, self.tables, explain=True
        )
        p = self.weights @ heads[:, 0, 0]
        return {
            "local": local[0, 0],
            "hand": hand[0, 0],
            "original": heads[0, 0, 0],
            "multiscale": p,
            "heads": heads[:, 0, 0],
            "maps": np.array(maps).reshape(4, 32, 32),
        }

    def repair(self, code, row, col):
        out = code.copy()
        out[row, col, 3] = self.inspect(code, row, col)["multiscale"].argmax()
        return out
