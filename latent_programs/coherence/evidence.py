"""From one mention, describe the support for any queried image locations."""

import json
from functools import lru_cache

import numpy as np

from affinity.features import pair_features, response
from affinity.support import model
from contours.support import trace

from .data import ROOT

NAMES = [
    "same_distance",
    "same_close",
    "same_peak",
    "same_color",
    "same_texture",
    "same_edge",
    "same_affinity",
    "same_best",
    "other_distance",
    "other_close",
    "other_peak",
    "other_color",
    "other_texture",
    "other_edge",
    "other_affinity",
    "other_best",
    "nearby_ratio",
    "strongest_ratio",
]
FIRST = 8
METHODS = ["spatial", "alone", "shifted", "full"]


def anchors(event):
    p, w = trace(event, "fit")
    return p[np.searchsorted(w.cumsum(), (np.arange(5) + 0.5) / 5)]


def rivals(event, other):
    if not len(other):
        return other
    center = anchors(event).mean(0)
    # Retain separated votes, including ones that lie within the target mask.
    used = [center]
    chosen = []
    for i in np.argsort(-other[:, 2], kind="stable"):
        point = other[i, :2]
        if np.min(np.linalg.norm(np.asarray(used) - point, axis=1)) < 0.064:
            continue
        chosen.append(i)
        used.append(point)
        if len(chosen) == 6:
            break
    return other[chosen]


def evidence(field, locations, sources, mass):
    plane = field[0]
    size = np.array(plane.shape[1::-1])
    u = (sources * size).astype("i4")
    v = (locations * size).astype("i4")
    n = len(locations)
    f = pair_features(field, np.repeat(u, n, axis=0), np.tile(v, (len(u), 1)))
    raw = response(f, model()["full"]).reshape(-1, n)
    g = f.reshape(len(u), n, -1)
    d = np.linalg.norm((sources[:, None] - locations[None]) * size, axis=-1) / min(size)
    close = np.exp(-(d**2) / 0.035)
    trust = np.log(0.2 + 0.8 * mass[:, None])
    joint = trust - 4 * d + np.clip(raw, -3, 3) * 0.5
    weights = np.exp(joint - joint.max(0))
    weights /= weights.sum(0)

    def mean(x):
        return (weights * x).sum(0)

    return np.column_stack(
        [
            mean(np.log1p(8 * d)),
            mean(close),
            close.max(0),
            mean(g[:, :, :4].mean(2)),
            mean(g[:, :, 5]),
            mean(g[:, :, 6]),
            mean(raw),
            joint.max(0),
        ]
    )


def features(field, event, other, locations, *, shifted=False):
    source = anchors(event)
    x = evidence(field, locations, source, np.ones(len(source)))
    rejected = rivals(event, other)

    def add(move):
        if not len(rejected):
            return np.column_stack([x, np.zeros((len(x), len(NAMES) - FIRST))])
        y = evidence(field, locations, (rejected[:, :2] + move) % 1, rejected[:, 2])
        return np.column_stack(
            [x, y, np.tanh((x[:, 0] - y[:, 0]) * 2), np.tanh(x[:, 7] - y[:, 7])]
        )

    return (add(0), add(0.5)) if shifted else add(0)


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((ROOT / "weights.json").read_bytes())
    assert data["columns"] == NAMES
    return [np.array(data[k]) / data["scale"] for k in ["alone", "full"]]


def predict(x, offset):
    solo, full = parameters()
    return np.stack([-x[:, 0], x[:, :FIRST] @ solo, offset @ full, x @ full])
