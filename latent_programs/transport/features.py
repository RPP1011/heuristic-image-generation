"""Neighborhoods from RGB only. One feature bank for training, testing and synthesis."""

import cv2
import numpy as np

SIDE = 128
N = 16
STEP = SIDE // N
GRID = (
    np.indices((N, N))[::-1].transpose(1, 2, 0).reshape(-1, 2).astype("f") + 0.5
) * STEP - 0.5
OFFSETS = np.mgrid[-1:2, -1:2][::-1].reshape(2, 9).T.astype("f")
SCALES = (5, 11, 21)
NAMES = [
    f"{kind}_{r}"
    for r in SCALES
    for kind in ("axis", "light", "relative_color", "energy")
]


def norm(v, reg):
    x = v.reshape(len(v), -1)
    return x / np.sqrt(np.square(x).sum(1, keepdims=True) + reg**2)


def blocks(rgb, points=GRID):
    assert rgb.shape == (SIDE, SIDE, 3)
    assert rgb.dtype == np.uint8
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    gray = cv2.GaussianBlur(lab[..., 0], (3, 3), 0.7)
    a = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=0.125)
    b = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=0.125)
    mag, angle = cv2.cartToPolar(a, b)
    theta = angle * (8 / np.pi)
    hist = np.stack(
        [np.maximum(0, 1 - abs((theta - k + 4) % 8 - 4)) * mag for k in range(8)],
        axis=-1,
    )
    bank = np.concatenate([hist, lab], axis=-1)
    out = []
    for r in SCALES:
        pooled = cv2.GaussianBlur(bank, (0, 0), r * 0.47)
        xy = np.asarray(points, dtype="f")[:, None, :] + OFFSETS[None] * r
        v = cv2.remap(
            pooled, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        edges = v[:, :, :8]
        color = v[:, :, 8:]
        luminance = color[:, :, 0]
        d = color - color[:, 4:5]
        total = edges.sum(2)
        root = np.sqrt(np.maximum(0, edges))
        # Remove the patch-wide orientation bias without discarding a consistent edge.
        root -= 0.52 * root.mean(1, keepdims=True)
        energy = np.log1p(total)
        out.extend(
            [
                norm(root, 1.5),
                norm(luminance - luminance.mean(1, keepdims=True), 22),
                norm(np.tanh(d / np.float32([42, 19, 19])), 0.88),
                norm(energy - energy.mean(1, keepdims=True), 0.6),
            ]
        )
    return out
