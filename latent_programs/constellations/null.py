"""Run exactly the same local refinement on independent random fields."""

import json

import cv2
import numpy as np

from contours.fit import XY
from discovery.hidden import interval
from quality.fit import SIDE
from transport.detail import study
from transport.register import warp

from .data import ROOT
from .register import align


def fields(rng, exponent):
    raw = rng.standard_normal((3, SIDE, SIDE))
    f = np.fft.fftfreq(SIDE)
    radius = np.hypot(f[None, :], f[:, None])
    spectrum = np.maximum(radius, 1 / SIDE) ** (-exponent)
    x = np.fft.ifft2(np.fft.fft2(raw) * spectrum).real
    standardized = (x - x.mean((1, 2), keepdims=True)) / x.std((1, 2), keepdims=True)
    return (
        (128 + 32 * standardized)
        .round()
        .clip(0, 255)
        .astype("uint8")[..., None]
        .repeat(3, axis=3)
    )


def distortions(move, inside):
    dy, dx = np.gradient(move + XY, axis=(1, 2))
    det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    trace = (dx**2 + dy**2).sum(-1)
    maxeig = 0.5 * (trace + np.sqrt(np.maximum(0, trace**2 - 4 * det**2)))
    return [
        float((det[:, inside] <= 0).mean()),
        float((maxeig[:, inside] > 4).mean()),
        float(np.linalg.norm(move[:, inside], axis=-1).mean()),
    ]


def trial(images):
    inside = np.zeros((SIDE, SIDE), bool)
    inside[24:-24, 24:-24] = True
    move = align(images, np.zeros((3, SIDE, SIDE, 2), "f"))
    registered = np.stack(
        [warp(a.astype("f"), XY + b) for a, b in zip(images, move, strict=True)]
    )
    scores = [study(x, inside)[:, 0] for x in (images, registered)]
    return np.r_[*scores, scores[1] - scores[0], distortions(move, inside)]


def run():
    cv2.setNumThreads(1)
    rng = np.random.default_rng(734721)
    doc = {
        "columns": [
            f"{name}_{scale}"
            for name in ["before", "after", "change"]
            for scale in [1, 3, 9]
        ]
        + ["fold", "stretch", "shift"],
        "spectra": [],
    }
    for exponent in range(3):
        x = np.stack([trial(fields(rng, exponent)) for _ in range(32)])
        report = interval(x)
        print(exponent, np.round(report[6:], 5), flush=True)
        doc["spectra"].append(
            {"exponent": -exponent, "rows": x.tolist(), "summary": report}
        )
    (ROOT / "null.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    run()
