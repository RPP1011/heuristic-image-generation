"""Probe image round trips with true opacity, support and pose supplied."""

import json
from copy import deepcopy
from itertools import product

import cv2
import numpy as np

from affinity.edits import png
from affinity.fit import regions
from affinity.generate import translate
from claims.fit import encode
from claims.generate import vocabulary
from consensus.weights import tiles
from contours.fit import XY
from discovery.geometry import decode, matrix, raster

from .probe import footprints
from .scene import PARENTS, PRIMARY, ROOT, instance, origin, planted

FIELDS = ("rgb", "type", "gain", "regions")
STEP = (12, -8)


def align(z, word, source):
    state = vocabulary()[word][0][0]
    active = state[..., 7] > 0
    alpha = (state[..., 7].astype("f") / 31).repeat(4, 0).repeat(4, 1)
    recovered = deepcopy(z)
    image = {"decoded": decode, "raster": raster}.get(source)
    view = image(z).astype("f") if image else None
    for i, g in enumerate(z["groups"][1:], 1):
        if source == "native":
            local = state.copy()
            local[..., 1:4][active] = [p["rgb"] for p in g["parts"]]
            rgb = tiles(local).astype("f")
            rgb[alpha == 0] = 0
        else:
            m = matrix(g)
            xy = (XY + 0.5 - origin(state)) @ m[:2, :2].T + m[:2, 2] - 0.5
            rgb = cv2.remap(
                view,
                xy.astype("f"),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        estimate = encode(rgb, alpha, np.zeros_like(alpha))
        ids = regions(np.stack([rgb] * 3), alpha)
        assert np.array_equal(state[..., 7], estimate[..., 7])
        new = instance(estimate, ids)
        new.update({k: g[k] for k in PARENTS})
        recovered["groups"][i] = new
    return recovered


def overlap(a, b):
    """Mean Jaccard over anchors, invariant to region numbering."""
    _, x, n = np.unique(a, return_inverse=True, return_counts=True)
    _, y, m = np.unique(b, return_inverse=True, return_counts=True)
    joint = x * len(m) + y
    both = np.bincount(joint)[joint]
    return float(np.mean(both / (n[x] + m[y] - both)))


def exchange(original, recovered, code):
    z = deepcopy(original)
    take = [field for bit, field in zip(code, FIELDS, strict=True) if bit == "1"]
    for g, b in zip(z["groups"][1:], recovered["groups"][1:], strict=True):
        if "regions" in take:
            g["regions"] = b["regions"].copy()
        for part, other in zip(g["parts"], b["parts"], strict=True):
            for field in take:
                if field != "regions":
                    part[field] = deepcopy(other[field])
    return z


def anchor(g):
    values = np.asarray(g["regions"])
    largest = np.bincount(values).argmax()
    idx = [i for i, n in enumerate(values) if n == largest]

    def rank(k):
        p = g["parts"][k]
        return -p["opacity"], p["x"] ** 2 + p["y"] ** 2, k

    return min(idx, key=rank)


def split(z, k):
    """Bisect the selected region in local x. Do not change a single cell."""
    other = deepcopy(z)
    g = other["groups"][1]
    labels = g["regions"]
    selected = labels[k]
    right = max(labels) + 1
    mid = np.median(
        [p["x"] for p, n in zip(g["parts"], labels, strict=True) if n == selected]
    )
    for i, p in enumerate(g["parts"]):
        if labels[i] == selected and p["x"] > mid:
            labels[i] = right
    return other


def record(name, z):
    (ROOT / "states" / (name + ".json")).write_text(
        json.dumps(z, separators=(",", ":")) + "\n"
    )
    (ROOT / (name + ".png")).write_bytes(png(decode(z)))


def movement(oracle, candidate, k):
    a, b = [np.asarray(z["groups"][1]["regions"]) for z in (oracle, candidate)]
    left, right = a == a[k], b == b[k]
    return {
        "moves": int(right.sum()),
        "selection_iou": float((left & right).sum() / (left | right).sum()),
    }


def details(oracle, candidate):
    rows = []
    for g, b in zip(oracle["groups"][1:], candidate["groups"][1:], strict=True):
        flipped = {
            field: sum(
                x[field] != y[field]
                for x, y in zip(g["parts"], b["parts"], strict=True)
            )
            for field in FIELDS[:3]
        }
        flipped["inactive_type"] = sum(
            x["type"] != y["type"] and not any(x["gain"])
            for x, y in zip(g["parts"], b["parts"], strict=True)
        )
        rows.append(
            {
                "cells": len(g["parts"]),
                "changed": flipped,
                "groups": [len(set(u["regions"])) for u in (g, b)],
                "membership_iou": overlap(g["regions"], b["regions"]),
            }
        )
    return rows


def run():
    cv2.setNumThreads(1)
    z = planted(PRIMARY)
    k = anchor(z["groups"][1])
    initial = decode(z).astype("i2")
    reference = translate(z, 1, k, *STEP)
    target = decode(reference).astype("i2")
    fixed = np.logical_or(*footprints(z))
    area = fixed | np.logical_or(*footprints(reference))

    def measure(v):
        before = decode(v).astype("i2")
        after = decode(translate(v, 1, k, *STEP)).astype("i2")
        return {
            **movement(z, v, k),
            "mae": float(abs(before - initial)[fixed].mean()),
            "edited_mae": float(abs(after - target)[area].mean()),
            "effect_mae": float(
                abs((after - before) - (target - initial))[area].mean()
            ),
            "edited_different": int((after != target).any(2).sum()),
        }

    twin = split(z, k)
    assert twin != z and np.array_equal(initial, decode(twin))
    record("moved", reference)
    record("twin", twin)
    record("twin-moved", translate(twin, 1, k, *STEP))
    result = {
        "switches": FIELDS,
        "anchor": k,
        "step": STEP,
        "reference": measure(z),
        "twin": measure(twin),
    }
    print(result, flush=True)
    for source in ("native", "raster", "decoded"):
        estimate = align(z, PRIMARY, source)
        assert exchange(z, estimate, "1111") == estimate
        table = {}
        for flags in product("01", repeat=4):
            code = "".join(flags)
            candidate = exchange(z, estimate, code)
            table[code] = measure(candidate)
            if source == "decoded" and code in {"1111", "0001", "1110"}:
                name = {"1111": "recovered", "0001": "regroup", "1110": "rebound"}[code]
                record(name, candidate)
                record(name + "-moved", translate(candidate, 1, k, *STEP))
        result[source] = {"cells": details(z, estimate), "scores": table}
        print(source, result[source]["cells"], table["1111"], flush=True)
    (ROOT / "inverse.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    run()
