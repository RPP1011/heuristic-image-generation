"""Marginalize over the actual pose and shape distributions before scoring."""

import json
from collections import defaultdict

import cv2
import numpy as np

from profiles.model import MARGIN, N
from recurrence import generate as prior

from . import fixed
from .data import ROOT
from .generate import fields
from .mesh import DRAWS, RHO, VERTICES, bound, faces, lattice

METHODS = ["previous", "fixed", "exchanged", "bent"]


def shape(state, offsets=0):
    xy = faces(VERTICES + offsets / 25, np.argwhere(state[..., 7] >= 16))
    size = 4 * N
    corners = xy.reshape(-1, 2)
    a, b = corners.min(0), corners.max(0)
    dst = (xy - (a + b) * 0.5) * (size / (MARGIN * max(b - a))) + (size - 1) * 0.5
    target = np.zeros((size, size), "uint8")
    cv2.fillPoly(target, list(np.rint(dst * 16).astype("i4")), 1, shift=4)
    return target.reshape(N, 4, N, 4).sum((1, 3)).astype("uint8")


def inspect(offsets):
    ratio = float(bound(offsets / 25) / 4)
    assert ratio <= RHO + 0.02
    xy = VERTICES + offsets / 25
    q = np.stack([xy[:-1, :-1], xy[:-1, 1:], xy[1:, 1:], xy[1:, :-1]], axis=2)
    assert np.array_equal(q[:-1, :, [3, 2]], q[1:, :, [0, 1]])
    assert np.array_equal(q[:, :-1, [1, 2]], q[:, 1:, [0, 3]])
    delta = np.roll(q, -1, 2) - q
    x, y = delta.transpose(3, 0, 1, 2)
    det = x * np.roll(y, -1, 2) - y * np.roll(x, -1, 2)
    assert (det > 0).all()
    return [ratio, float(det.min() / 16)]


def forecasts():
    book = fields()
    base = prior.vocabulary()
    current = fixed.vocabulary()
    assert list(book) == list(base) == list(current)
    result = []
    stats = defaultdict(list)
    for words in (list(book)[:64], list(book)[64:]):
        assert words == sorted(words)
        for w, wrong in zip(words, words[1:] + words[:1], strict=True):
            for j, ((old, *_), (state, *_), nodes) in enumerate(
                zip(base[w], current[w], book[w], strict=True)
            ):
                neighbor = book[wrong][j % len(book[wrong])]
                a, b = shape(old), shape(state)
                for k, mix in enumerate(DRAWS):
                    offset = lattice(nodes, mix)
                    stats[w].append(inspect(offset))
                    x = shape(state, lattice(neighbor, mix))
                    y = shape(state, offset)
                    result.append((w, wrong, j, k, [a, b, x, y]))
    return result, stats


def run():
    cv2.setNumThreads(1)
    results, stats = forecasts()
    w, wrong, j, k, v = zip(*results, strict=True)
    assert len(results) == 475 * 6
    np.savez_compressed(
        ROOT / "predictions.npz",
        words=w,
        wrong=wrong,
        pose=j,
        draw=k,
        masks=v,
        methods=METHODS,
    )
    values = np.concatenate(list(stats.values()))
    report = {
        "meshes": len(results),
        "cells": len(results) * 48**2,
        "largest_bound": float(values[:, 0].max()),
        "minimum_corner_determinant": float(values[:, 1].min()),
        "columns": ["bound", "minimum_corner_determinant"],
        "by_word": stats,
    }
    print({k: v for k, v in report.items() if k != "by_word"})
    (ROOT / "mesh.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    run()
