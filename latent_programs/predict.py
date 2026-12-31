"""Conditional prediction with a shared, editable dictionary and no neural layers."""

import numpy as np

from vocabulary import RUN, expand

ARMS = ("recon", "mask", "scale", "joint")
SEEDS = (410, 411, 412)
TASKS = ("corners", "center", "x2", "x4")


def library(arm, seed=SEEDS[0]):
    levels = [np.load(RUN / "book.npy")]
    with np.load(RUN / f"predict_{seed}.npz") as z:
        for j in range(1, 4):
            levels.append(expand(levels[-1], z[f"{arm}_{j}"]))
    return levels


def visible(s, corner):
    """Mask locations are fixed, independent of image contents."""
    y, x = np.mgrid[:s, :s]
    r, c = (
        (s // 4, s // 4)
        if corner == 4
        else (corner // 2 * (s // 2), corner % 2 * (s // 2))
    )
    return ~((y >= r) & (y < r + s // 2) & (x >= c) & (x < c + s // 2)).ravel()


def down(a, s, d):
    return a.reshape(-1, s // d, d, s // d, d).mean((2, 4)).reshape(len(a), -1)


def up(a, s, d):
    return a.reshape(-1, s // d, s // d).repeat(d, 1).repeat(d, 2).reshape(len(a), -1)


def infer(book, source, s, corner=None, factor=None):
    """Supply ONLY visible values or coarse pixels. Returns ID, gain and prediction."""
    if (corner is None) == (factor is None):
        raise ValueError("choose exactly one observation")
    source = np.asarray(source, np.float32).reshape(1, -1)
    obs = book[:, visible(s, corner)] if corner is not None else down(book, s, factor)
    if source.shape[1] != obs.shape[1]:
        raise ValueError("wrong observed size")
    a = obs - obs.mean(1, keepdims=True)
    energy = (a * a).sum(1).clip(min=1e-8)
    dot = a @ (source - source.mean()).ravel()
    k = int((dot / np.sqrt(energy)).argmax())
    gain = float(max(dot[k], 0) / energy[k])
    if corner is not None:
        out = source.mean() + gain * (book[k] - obs[k].mean())
        out[visible(s, corner)] = source.ravel()
    else:
        out = up(source, s, factor)[0] + gain * (
            book[k] - up(obs[k : k + 1], s, factor)[0]
        )
    return k, gain, out.reshape(s, s).clip(0, 255)
