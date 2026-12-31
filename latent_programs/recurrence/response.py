"""Estimate a word's structural contrast from other photos only."""

import json
from functools import lru_cache

import cv2
import numpy as np

from referents.memory import rule
from referents.support import predict

from .data import ROOT
from .features import DIM, STRIDE, contrast
from .moments import Q

METHODS = ["previous", "common", "exchanged", "word"]


@lru_cache(maxsize=1)
def weights():
    w = json.loads((ROOT / "weights.json").read_text())
    assert w["dim"] == DIM and w["scale"] == Q
    p = np.zeros((DIM, DIM))
    p[np.triu_indices(DIM)] = np.array(w["precision"]) / Q
    return p + np.triu(p, 1).T, np.array(w["mean"]) / Q


@lru_cache(maxsize=2)
def memory(phase):
    raw = json.loads((ROOT / (phase + ".json")).read_text())
    return {k: np.array(v) for k, v in raw.items()}


def directions(w, phase, own=None):
    p, common = weights()
    d = memory(phase)
    order = sorted(d)
    word = d[w] if own is None else d[w] - own

    def shrink(t):
        m = t / Q
        assert m[0] > 0
        return (m[1:] + 12 * common) / (m[0] + 12)

    other = d[order[(order.index(w) + 1) % len(order)]]
    return (np.stack([common, shrink(other), shrink(word)]) @ p).astype("f")


def unpointed(x, w, phase, own=None):
    beta = directions(w, phase, own)
    response = x @ beta.T
    # Downweight generic saliency to preserve distinctive structure.
    return 1.5 * response - 0.75 * response[..., :1]


def upscale(raw, shape):
    xy = (np.indices(shape, dtype="f")[::-1].transpose(1, 2, 0) - 1) / STRIDE
    return cv2.remap(raw, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def infer(image, field, x, event, cue, phase, train=False, *, constrain=None):
    own = None
    if train:
        mass = float(np.clip(cue[0] @ rule(), 0.25, 1.10))
        own = np.rint(Q * mass * np.r_[1, contrast(x, event, image.shape[:2])]).astype(
            "int64"
        )
    raw = unpointed(x, event[0], phase, own)
    responses = upscale(raw, image.shape[:2]).transpose(2, 0, 1)
    mods = 1.35 * responses.clip(-1.65, 1.65)
    if train:
        mods = mods[-1:]
    views = predict(
        image,
        event,
        cue,
        phase,
        field,
        training=train,
        structure=mods,
        constrain=constrain,
    )
    return views, responses
