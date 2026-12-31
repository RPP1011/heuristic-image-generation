"""Refine ownership without naming, cropping or labeling a competing object."""

import cv2
import numpy as np

from contours.support import path_shape, trace
from seams.cut import evidence, links, refine

from .evidence import features, predict

METHODS = ["previous", "alone", "shifted", "full"]


def partition(rgb, field, event, cue, seed, *, controls):
    h, w = seed.shape
    xy = np.indices((h, w), dtype="f")[::-1].transpose(1, 2, 0) + 0.5
    grid = xy[1::4, 1::4].reshape(-1, 2) / [w, h]
    values = predict(*features(field, event, cue[1], grid, shifted=True))
    _, _, radius, _ = path_shape(*trace(event, "fit"), seed.shape)
    local = evidence(rgb, seed, radius)
    links_rgb = links(rgb)
    interior = seed > 0.5
    near = cv2.dilate(interior.astype("uint8"), np.ones((11, 11), "uint8")) > 0
    around = near & ~interior

    def cut(score):
        plane = score.reshape(xy[1::4, 1::4].shape[:2]).astype("f")
        a = cv2.remap(
            plane,
            (xy - 1.5) / 4,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pos = np.median(a[interior])
        neg = np.median(a[around]) if around.any() else pos
        centered = (a - (0.62 * pos + 0.38 * neg)) / max(0.10, a[near].std())
        edge = 1.42 * np.clip(centered, -2, 2) + 0.52 * local
        return refine(seed, radius, edge, links_rgb)

    return [seed, *map(cut, values[1:])] if controls else cut(values[-1])
