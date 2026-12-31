"""Latent signed moments and joint environmental constraints. No layer rasters."""

from functools import lru_cache

import cv2
import numpy as np

from assemblies.relations import dictionary
from backdrops.haar import merge, orient, prediction
from confluence.field import CROSS, EDGE, ENV, OBS, STEPS, TIE, statistics
from confluence.field import solve as legacy

from .choice import HAAR, quantize


@lru_cache(1)
def learned():
    return dictionary().reshape(64, 4, 4).astype(float)


def signed_landmarks(node):
    # Sample the original learned pattern within every transformed point
    # instead of first reducing it to a quadrant average.
    points = np.asarray(node["points"], int)
    angle = np.deg2rad(node["angle"])
    rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    scale = np.array([node["width"], node["height"]]) / 100.0
    count = np.maximum(4, np.ceil(4 * scale).astype(int))
    delta = np.stack(
        np.meshgrid(*[(np.arange(n) + 0.5) * 4 / n - 2 for n in count]), -1
    ).reshape(-1, 2)
    site = ((points[:, None, :2] + delta) * scale) @ rot + [node["x"], node["y"]]
    x, y = np.floor(site).astype(int).transpose(2, 0, 1)
    valid = (x >= 0) & (x < 256) & (y >= 0) & (y < 256)
    offset = (2 + delta).astype(int)
    amp = learned()[points[:, None, 3], offset[:, 1], offset[:, 0]]
    value = (
        points[:, 4:7].mean(1, keepdims=True)
        + points[:, 7:10].mean(1, keepdims=True) * amp
    )
    # Sparse projected moments. Every sample is measured in the coordinates
    # of a single cell. The order of the points is immaterial.
    address = ((y // 2) * 128 + x // 2) * 4 + 2 * (y % 2) + x % 2
    return address[valid], np.rint(value[valid] * 256).astype("i8")


def contrasts(nodes):
    ids, values = zip(*(signed_landmarks(g) for g in nodes), strict=True)
    idx = np.concatenate(ids)
    mass = np.bincount(idx, minlength=65536).reshape(16384, 4)
    valid = mass.min(1) > 0
    sums = np.bincount(idx, weights=np.concatenate(values), minlength=65536).reshape(
        16384, 4
    )
    contrast = (sums[valid] / mass[valid]) @ HAAR[:, 1:] * (255 / 31 / 256 / 4)
    return valid, contrast


def predict(x):
    gray = (x.mean(2) * (255 / 31)).astype("f")
    coeff, _, vertical = prediction(gray)
    return orient(coeff, vertical).astype(float)


def condition(x, evidence):
    estimate = predict(x)
    if evidence is not None:
        valid, measured = evidence
        rows = estimate.reshape(-1, 3)
        rows[valid] = 0.25 * rows[valid] + 0.75 * measured
    return estimate


def offsets(h0):
    # Zero-mean within each 4x4 set of child sites. Use the existing
    # multiscale conditional means. Never sample innovations.
    v = h0.astype("f") * np.float32(255 / 31)
    for _ in range(2):
        d, _, vertical = prediction(v)
        v = merge(v, orient(d, vertical))
    children = v.reshape(32, 4, 32, 4, 3).astype(float) * (31 / 255)
    return (children - children.mean((1, 3), keepdims=True)).reshape(128, 128, 3)


def solve(problem, *, steps=STEPS, feedback=True):
    h0 = np.asarray(problem["ambient"], float) / 256.0
    if h0.shape == (16, 16, 3):
        return legacy(problem, steps=steps, feedback=feedback)
    if h0.shape != (32, 32, 3) or h0.min() < 0 or h0.max() > 31:
        raise ValueError("Use 32 by 32 ambient measurements in fixed RGB5 units")
    count, sums = statistics(problem["nodes"])
    h = h0.copy()
    x = np.full((128, 128, 3), 15.5)
    inv = 1 / (OBS * count + 4 * EDGE + TIE)
    base = OBS * sums + TIE * offsets(h0)
    # The 32-grid has a quarter of the old prior precision per site
    # and a quarter as many children, keeping aggregate influence fixed.
    for _ in range(steps):
        nbr = cv2.filter2D(x, -1, CROSS, borderType=cv2.BORDER_REPLICATE)
        local = (base + EDGE * nbr).reshape(32, 4, 32, 4, 3)
        x = (local + TIE * h[:, None, :, None, :]).reshape(128, 128, 3) * inv
        if feedback:
            h = (ENV / 4 * h0 + TIE * x.reshape(32, 4, 32, 4, 3).sum((1, 3))) / (
                ENV / 4 + TIE * 16
            )
    return x, h


def infer(problem, *, linked=True):
    x, _ = solve(problem)
    coeff = condition(x, contrasts(problem["nodes"]))
    return {"tokens": quantize(x, coeff, linked=linked).tolist()}
