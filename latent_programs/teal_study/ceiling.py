"""Exact nearest representable 8-bit image for the fixed block decoder.

This is a diagnostic on target pixels only. The authored scene never uses
these tokens. Each block shares an AC pattern and gain across RGB, while
the three 5-bit DC levels can be chosen separately once those are fixed.
"""

import numpy as np

from codec import render
from confluence.code import book


def candidates():
    # Get the actual clipped, rounded decoder outputs for all scalar levels.
    pattern, gain, base = np.indices((256, 16, 32), dtype=np.uint8)
    z = np.stack((base, base, base, pattern, gain), axis=-1).reshape(-1, 1, 1, 5)
    x = render(z, book())[..., 0].round().reshape(-1, 16)
    return np.ascontiguousarray(x, dtype=np.float32)


def nearest(target, batch=64):
    h, w, c = target.shape
    if c != 3 or target.dtype != np.uint8 or h % 4 or w % 4:
        raise ValueError("Expected RGB8 and complete 4 by 4 blocks")
    cells = target.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 3, 16)
    basis = candidates()
    norm = np.sum(basis**2, axis=1)
    # All dot products and distances are integers below 2**24. The omitted
    # target norm is constant across all choices for a given block.
    twice = np.ascontiguousarray(-2 * basis.T)
    tokens = np.empty((len(cells), 5), np.uint8)
    scores = np.empty(len(cells), np.int64)
    for start in range(0, len(cells), batch):
        a = cells[start : start + batch].astype(np.float32)
        n = len(a)
        error = np.empty((n, 4096), dtype=np.float32)
        error.fill(0)
        for channel in range(3):
            d = a[:, channel] @ twice
            d += norm
            error += d.reshape(n, 4096, 32).min(axis=2)
        use = error.argmin(axis=1)
        # Recover the independent DC indices only for the winning AC pair.
        choices = basis.reshape(4096, 32, 16)[use]
        dc_error = ((a[:, :, None] - choices[:, None]) ** 2).sum(axis=3)
        z = tokens[start : start + n]
        z[:, :3] = dc_error.argmin(axis=2)
        z[:, 3] = use // 16
        z[:, 4] = use % 16
        scores[start : start + n] = error.min(axis=1) + (a * a).sum(axis=(1, 2))
    z = tokens.reshape(h // 4, w // 4, 5)
    actual = render(z[None], book())[0].round().astype(np.int32)
    err = ((actual - target) ** 2).reshape(h // 4, 4, w // 4, 4, 3).sum(axis=(1, 3, 4))
    np.testing.assert_array_equal(err.ravel(), scores)
    return z
