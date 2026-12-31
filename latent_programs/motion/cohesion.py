"""Learn edge costs by counting future geometric separation, without labels."""

from pathlib import Path

import cv2
import numpy as np

from .edit import quantize
from .forecast import norm
from .geometry import GRID
from .match import displacement
from .source import get, scenes

POINTS = GRID.reshape(-1, 2)
IDS = np.arange(1024).reshape(32, 32)
U = np.r_[IDS[:, :-1].ravel(), IDS[:-1, :].ravel()]
V = np.r_[IDS[:, 1:].ravel(), IDS[1:, :].ravel()]
SHAPE = (6, 6, 4, 3)
STARTS = (2, 7, 12, 17)
WEIGHTS = Path("run/motion_cohesion.npz")


def sample(field, xy):
    return cv2.remap(
        field,
        xy.astype("f")[:, None, :],
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[:, 0]


def pair(a, b):
    return -displacement(b, a), -displacement(a, b)


def measure(fields, xy):
    forward, reverse = fields
    v = quantize(sample(forward, xy)).astype("f") * 0.25
    reverse_v = quantize(sample(reverse, xy + v)).astype("f") * 0.25
    err = norm(v + reverse_v)
    outside = ((xy + v < 0) | (xy + v > 127) | (xy < 0) | (xy > 127)).any(1)
    return v, np.where(outside, 128, err)


def evidence(frame, past):
    color = np.rint(frame.reshape(32, 4, 32, 4, 3).mean((1, 3)) * 31 / 255).reshape(
        -1, 3
    )
    v, e = measure(past, POINTS)
    speed = norm(v)
    c = norm(color[U] - color[V])
    d = norm(v[U] - v[V])
    state = np.ravel_multi_index(
        (
            np.digitize(c, [1, 3, 6, 10, 16]),
            np.digitize(d, [0.125, 0.4, 0.75, 1.5, 3]),
            np.digitize(np.maximum(speed[U], speed[V]), [0.5, 1.5, 4]),
            np.digitize(np.maximum(e[U], e[V]), [0.5, 1.5]),
        ),
        SHAPE,
    )
    return state, c, d


def target(future):
    xy = POINTS.copy()
    good = np.ones(len(xy), bool)
    for step in future:
        v, e = measure(step, xy)
        good &= e <= 1.5
        xy += v
    stretch = abs(norm(xy[U] - xy[V]) - 4)
    return good[U] & good[V], stretch >= 1


def table(counts):
    # Back off to the pooled motion/color bins when observations are scarce.
    total, yes = counts.reshape(2, *SHAPE)
    coarse = (yes.sum((2, 3)) + 1) / (total.sum((2, 3)) + 2)
    prob = (yes + 24 * coarse[:, :, None, None]) / (total + 24)
    return np.rint(255 * prob).astype("u1").ravel()


def main():
    cv2.setNumThreads(1)
    digest = get("train", 0)
    counts = np.zeros((2, np.prod(SHAPE)), np.int64)
    ids = []
    for s in scenes("train", 0):
        ids.append(s["id"])
        frames = s["rgb"]
        for t in STARTS:
            state, _, _ = evidence(frames[t], pair(frames[t], frames[t - 1]))
            valid, split = target([pair(frames[i], frames[i + 1]) for i in (t, t + 1)])
            np.add.at(counts[0], state[valid], 1)
            np.add.at(counts[1], state[valid & split], 1)
    assert len(ids) == 10
    WEIGHTS.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        WEIGHTS, counts=counts, prob=table(counts), ids=ids, sha256=digest
    )
    print(WEIGHTS, counts.sum(axis=1), np.count_nonzero(counts[0]))


if __name__ == "__main__":
    main()
