"""Two scales of oriented edge, texture and relative luminance statistics."""

import cv2
import numpy as np

from contours.support import trace

STRIDE = 4
SCALES = (1.8, 4.0)
ANGLES = 6
DIM = 2 * 3 * (9 + 7)


def centers(shape):
    h, w = shape
    y, x = np.mgrid[1:h:STRIDE, 1:w:STRIDE]
    return np.stack([x, y], axis=-1).astype("f")


def features(image):
    """Horizontal reflection is tied within each patch, before estimating moments."""
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f")
    y = cv2.GaussianBlur(y, (3, 3), 0.75)
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    length, angle = cv2.cartToPolar(dx, dy)
    u = angle * (ANGLES / np.pi)
    edge = np.stack(
        [
            np.maximum(0, 1 - abs((u - j + ANGLES / 2) % ANGLES - ANGLES / 2)) * length
            for j in range(ANGLES)
        ],
        axis=-1,
    )
    field = np.concatenate([edge, y[..., None], (y * y)[..., None]], axis=2)
    xy = centers(y.shape)
    parts = []
    for sigma in SCALES:
        blurred = cv2.GaussianBlur(field, (0, 0), sigma)

        def at(x, b, blurred=blurred, sigma=sigma):
            return cv2.remap(
                blurred,
                xy + np.float32([x, b]) * sigma * 2.1,
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )

        ref = at(0, 0)[..., 6]

        def code(v, ref=ref):
            grad = v[..., :ANGLES]
            total = grad.sum(-1, keepdims=True)
            hist = np.sqrt(np.maximum(0, grad) / (total + 2))
            std = np.sqrt(np.maximum(0, v[..., 7] - v[..., 6] ** 2))
            detail = np.stack(
                [
                    np.log1p(total[..., 0]),
                    np.log1p(std),
                    np.tanh((v[..., 6] - ref) / 32),
                ],
                axis=2,
            )
            return np.concatenate([hist, detail], axis=2)

        for b in (-1, 0, 1):
            left, right, mid = [code(at(k, b)) for k in (-1, 1, 0)]
            # Mirroring in x reverses the unsigned orientation bins.
            flip = [0, 5, 4, 3, 2, 1, 6, 7, 8]
            parts.append(0.5 * (left + right[..., flip]))
            parts.append((0.5 * (mid + mid[..., flip]))[..., [0, 1, 2, 3, 6, 7, 8]])
    x = np.concatenate(parts, axis=2)
    assert x.shape[2] == DIM and np.isfinite(x).all()
    return x - x.mean((0, 1), dtype="d").astype("f")


def contrast(x, event, shape):
    """Equal units per observation, even when a pointer stays down for a long time."""
    p, weights = trace(event, "fit")
    cursor = np.zeros(shape, "f")
    u, v = (p * shape[::-1]).astype(int).T
    np.add.at(cursor, (v, u), weights)
    near = cv2.GaussianBlur(cursor, (0, 0), max(2.0, min(shape) * 0.048))[
        1::STRIDE, 1::STRIDE
    ].astype("d")
    near /= near.sum()
    away = np.exp(-1.5 * near.size * near)
    coeff = near - away / away.sum()
    return coeff.ravel() @ x.reshape(-1, DIM)
