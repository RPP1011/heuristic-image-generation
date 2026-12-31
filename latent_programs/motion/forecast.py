"""Fit just the switch among six hand-written motion hypotheses."""

import cv2
import numpy as np

from .track import observe

NAMES = ("still", "affine", "velocity", "acceleration", "median", "robust")
PIXELS = np.stack(np.meshgrid(*[np.arange(128, dtype="f")] * 2), -1)
CONTEXTS = (3, 3, 3, 2)


def norm(a):
    return np.linalg.norm(a, axis=-1)


def options(frames):
    o = observe(frames)
    v = o["flow"]
    m = cv2.medianBlur(v, 3)
    a = v - o["previous"]
    state = np.ravel_multi_index(
        (
            o["valid"].astype(int) + o["previous_valid"],
            np.digitize(norm(v - o["camera"]), [0.5, 2]),
            np.digitize(norm(v - m), [0.25, 1]),
            (norm(a) > 0.75).astype(int),
        ),
        CONTEXTS,
    )
    return state, np.stack((0 * v, o["camera"], v, v + a, m, o["forecast"])), o


def score(current, future, field):
    xy = PIXELS + field.repeat(4, axis=0).repeat(4, axis=1)
    target = cv2.remap(
        future, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return np.abs(current.astype("f") - target).reshape(32, 4, 32, 4, 3).mean((1, 3, 4))


def update(sums, frames):
    state, fields, _ = options(frames[:3])
    costs = [score(frames[2], frames[3], f) for f in fields]
    np.add.at(sums, state, np.stack([np.ones_like(state), *costs], -1))


def switches(sums):
    # Require a cumulative saving of 32 grey levels to depart from robust.
    penalties = sums[:, 1:].copy()
    penalties[:, :-1] += 32
    return penalties.argmin(-1).astype("u1")


def select(table, state, fields):
    y, x = np.indices(state.shape)
    return fields[table[state], y, x]
