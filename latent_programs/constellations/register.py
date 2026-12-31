"""Use neighborhoods to initialize a continuous RGB registration with local phase refinement."""

import cv2
import numpy as np

from contours.fit import XY, average
from contours.fit import register as previous
from quality.fit import SIDE, blur
from transport.features import GRID
from transport.features import SIDE as SMALL
from transport.match import field
from transport.register import warp

from .match import descriptor, prediction


def step(image, sigma):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f")
    level = blur(gray, sigma)
    high = level - blur(gray, 3.7 * sigma)
    return high / np.sqrt(blur(high * high, 2.1 * sigma) + 45.0)


def limit(move, radius):
    return move * np.minimum(
        1, radius / np.maximum(0.001, np.linalg.norm(move, axis=2, keepdims=True))
    )


def update(a, b, sigma):
    # Weighted normal equations of the local brightness residual in a shared frame.
    avg = (a + b) * 0.5
    x = cv2.Sobel(avg, cv2.CV_32F, 1, 0, scale=0.125)
    y = cv2.Sobel(avg, cv2.CV_32F, 0, 1, scale=0.125)
    e = a - b
    weight = 1 / np.sqrt(1 + e * e)
    terms = np.stack([x * x, x * y, y * y, x * e, y * e], axis=-1) * weight[..., None]
    xx, xy, yy, xt, yt = blur(terms, 1.45 * sigma).transpose(2, 0, 1)
    ridge = 0.013 / (sigma * sigma)
    xx += ridge
    yy += ridge
    det = xx * yy - xy**2
    offset = np.stack([yy * xt - xy * yt, xx * yt - xy * xt], axis=2) / det[..., None]
    return limit(offset, 1.35 * sigma)


def align(images, initial, *, refine=True):
    # Displace the three underlying views, always resampling from originals.
    move = np.stack(initial)
    if refine:
        for sigma in [3.2, 1.55, 0.76]:
            planes = [step(image, sigma) for image in images]
            for _ in range(3):
                light = np.stack(
                    [warp(a, XY + d) for a, d in zip(planes, move, strict=True)]
                )
                center = average(light)
                inc = np.stack([update(center, b, sigma) for b in light])
                inc -= average(inc)
                move = np.stack(
                    [
                        blur(m + 0.79 * u, 0.58 * sigma)
                        for m, u in zip(move, inc, strict=True)
                    ]
                )
    return move


def face(group):
    oriented = list(group)

    def prepare(v, flip):
        return descriptor(
            cv2.resize(
                v.rgb[:, :: -1 if flip else 1],
                (SMALL, SMALL),
                interpolation=cv2.INTER_AREA,
            )
        )

    anchor = prepare(*group[0])
    hints = []
    for i, (v, flip) in enumerate(group[1:], 1):
        shift, strength, turn = prediction(
            anchor, prepare(v, flip), prepare(v, not flip), controls=False
        )
        if turn:
            oriented[i] = (v, not flip)
            shift[..., 0] = SMALL - 1 - 2 * field(GRID)[..., 0] - shift[..., 0]
        hints.append((shift, strength))
    return oriented, hints


def match(group, *, refine=True):
    # External calls always start with the stored initial orientations.
    oriented, hints = face(group)
    (_, _, contexts), maps = previous(oriented, return_maps=True)
    images = [v.rgb[:, :: -1 if flip else 1].copy() for v, flip in oriented]
    signed = [v.sdf[:, :: -1 if flip else 1].copy() for v, flip in oriented]
    scale = SIDE / SMALL
    delta = [np.zeros_like(XY)]
    strength = [np.ones(XY.shape[:2], "f")]
    for i, (shift, conf) in enumerate(hints, 1):
        logits = cv2.resize(conf, (SIDE, SIDE))
        guess = cv2.resize(shift, (SIDE, SIDE)) * scale
        start = maps[i] - maps[0]
        gate = (0.12 + 0.68 * logits)[..., None]
        delta.append(start + blur(limit(guess - start, 23.0) * gate, 3.1))
        strength.append(logits)
    initial = np.stack(delta) - blur(average(delta), 4.0)
    moves = align(images, initial, refine=refine)
    grids = XY + moves
    aligned = [
        np.stack(
            [warp(a.astype("f"), grid) for a, grid in zip(bank, grids, strict=True)]
        )
        for bank in (images, signed)
    ]
    meta = {
        "facing": [flip for _, flip in oriented],
        "turns": sum(a[1] != b[1] for a, b in zip(group, oriented, strict=True)),
        "phase_shift": float(np.linalg.norm(moves - initial, axis=-1).mean()),
    }
    return (*aligned, contexts), moves, np.stack(strength), meta


def registration(group):
    return match(group)[0]
