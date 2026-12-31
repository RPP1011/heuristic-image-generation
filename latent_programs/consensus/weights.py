"""Replay the exact intermediate material and ablate the learned spatial votes."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import material
from assemblies.relations import dictionary
from contours.fit import average, register
from discovery.geometry import readout
from discovery.learn import quantize
from discovery.review import SET
from quality.data import BASE
from quality.fit import encode
from recurrence.fit import view
from transport.detail import study

from .data import MODELS, ROOT
from .fusion import Q, fuse, registered, silhouette
from .score import save
from .shape import MODELS as BANKS


@lru_cache
def shared():
    with np.load(BASE / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    return dictionary().reshape(64, 4, 4), np.zeros_like(links)


def tiles(s):
    bank, _ = shared()
    pixels = (
        s[..., None, None, 1:4].astype("f")
        + bank[s[..., 0], :, :, None] * s[..., None, None, 4:7]
    )
    return (pixels.transpose(0, 2, 1, 3, 4).reshape(192, 192, 3) * 255 / 31).clip(
        0, 255
    )


def metric(x, y, a):
    def g(image):
        return np.stack(np.gradient(image.astype("d").mean(2)))[:, a].ravel()

    u, v = g(x), g(y)
    return [
        float(abs(x.astype("d") - y)[a].mean()),
        float((u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)),
    ]


def flat(state):
    out = state.copy()
    inside = state[..., 7] >= 16
    out[..., 1:4] = np.rint(state[inside, 1:4].mean(0))
    return out


def replay(group, state, ids, previous):
    if previous:
        aligned, signed, _ = register(group)
        image, coeff = material(aligned, signed, ids)
        alpha = np.clip(0.5 + average(signed.clip(-13, 13)) / 4, 0, 1)
    else:
        aligned, signed, _ = registered(group)
        image, q = fuse(aligned)
        coeff = q / Q
        alpha = silhouette(signed)
    variation = np.sqrt(average((aligned - average(aligned)) ** 2).mean(2))
    np.testing.assert_array_equal(encode(image, alpha, variation), state)
    bank, zeros = shared()
    alternate = quantize(image, alpha, zeros, bank.reshape(64, 16))
    np.testing.assert_array_equal(
        alternate[..., [1, 2, 3, 7]], state[..., [1, 2, 3, 7]]
    )
    active = state[..., 7] >= 16
    inside = active.repeat(4, 0).repeat(4, 1)
    inner = (
        cv2.erode(
            inside.astype("uint8"),
            np.ones((9, 9), "uint8"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    shares = (
        coeff[:, ids[active] - 1].mean(1)[None]
        if previous
        else coeff[:, :, inside].mean(2)
    )
    prior = tiles(state)
    no_detail = state.copy()
    no_detail[..., 4:7] = 0
    stages = [
        prior,
        readout(prior),
        readout(tiles(alternate)),
        readout(tiles(no_detail)),
        readout(tiles(flat(state))),
    ]
    gains = state[active, 4:7]
    changed = state[..., 0][active] != alternate[..., 0][active]
    row = {
        "cells": int(active.sum()),
        "shares": shares.tolist(),
        "summary": [
            float(changed.mean()),
            float((gains == 0).all(1).mean()),
            float(abs(gains).mean()),
            float(state[active, 8].mean()),
            float((state[active, 7] < 31).mean()),
            float(variation[inside].mean()),
        ],
        "errors": [metric(x, image, inside) for x in stages],
        "interior": study(aligned, inner, [image, *stages]).tolist()
        if inner.any()
        else None,
        "source_errors": [metric(x, image, inside) for x in aligned],
        "motifs": np.bincount(state[active, 0], minlength=64).tolist(),
        "indices_without_votes": np.bincount(
            alternate[active, 0], minlength=64
        ).tolist(),
    }
    return row, alternate[..., [0, 4, 5, 6]]


def one(item):
    cv2.setNumThreads(1)
    w, sources = item

    @lru_cache
    def get(uid):
        return view((uid, (w, 0.0)))

    data = {}
    changes = []
    for j, (m, model, entries) in enumerate(zip(MODELS, BANKS, sources, strict=True)):
        rows = data[m] = []
        bank = model.vocabulary()[w]
        for t, (state, _, ids) in zip(entries, bank, strict=True):
            group = [
                (get(uid), flip)
                for uid, flip in zip(t["sources"], t["mirror"], strict=True)
            ]
            row, alt = replay(group, state, ids, j == 0)
            rows.append(row)
            if j == 2:
                changes.append(alt)
    return w, data, changes


def run():
    sources = [
        json.loads((m.ROOT / "base-sources.json").read_bytes())
        | json.loads((m.ROOT / "lessons-sources.json").read_bytes())
        for m in BANKS
    ]
    jobs = [(w, [s[w] for s in sources]) for w in [*SET["words"], *SET["lessons"]]]
    records = {}
    changes = {}
    with ProcessPoolExecutor(3) as pool:
        for w, data, alt in pool.map(one, jobs):
            records[w] = data
            changes[w] = alt
            if len(records) % 10 == 0:
                print(len(records), flush=True)
    assert sum(len(v) for v in changes.values()) == 475
    save("weight-rows", records)
    np.savez_compressed(ROOT / "without-votes.npz", **changes)


if __name__ == "__main__":
    run()
