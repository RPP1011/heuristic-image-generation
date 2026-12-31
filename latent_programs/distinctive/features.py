"""Use only color, gradient layout and occupancy of an inferred region."""

import cv2
import numpy as np

SIDE = 96
POINTS = 16


def unit(x):
    return x / np.maximum(1e-6, np.linalg.norm(x, axis=-1, keepdims=True))


def describe(rgb, mask):
    # Equal grid precision at fit and transfer. Preserve the aspect of the photo.
    h, w = rgb.shape[:2]
    support = (
        cv2.resize(mask.astype("f"), (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
    )
    if not support.any():
        return None
    inside = cv2.resize(
        support.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT
    )
    x, y, a, b = cv2.boundingRect(inside)
    assert a * b > 0
    center = np.array([x + a * 0.5, y + b * 0.5])
    frame = np.moveaxis(np.indices((SIDE, SIDE))[::-1], 0, -1) + 0.5 - SIDE / 2
    xy = (frame * (1.1 * max(a, b) / SIDE) + center - 0.5).astype("f")
    im = cv2.remap(rgb, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.remap(inside.astype("f"), xy, None, cv2.INTER_LINEAR)
    valid = (m >= 0.5).astype("uint8")
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype("f")
    # Confidence that the region is legible at thumbnail scale and separates from
    # its immediate surroundings. A single rule across words and aspect ratios.
    rim = cv2.dilate(valid, np.ones((11, 11), "uint8")) > valid
    color = lab[valid > 0].mean(0)
    contrast = np.linalg.norm(color - lab[rim].mean(0)) if rim.any() else 0.0
    area = inside.mean()
    border = sum([x == 0, y == 0, x + a == w, y + b == h])
    fill = inside.sum() / float(a * b)
    generic = (
        0.61 * np.log(area + 0.015)
        - 0.53 * border
        + 0.86 * min(contrast / 60, 1)
        + 0.50 * np.sqrt(fill)
        - 0.80 * max(0, area - 0.58) / 0.42
    )

    whole, feature = appearance(lab, m, valid)
    return float(generic), whole, feature


def appearance(lab, m, valid, *, dense=False):
    # Whole-shape overlap, color histograms and HOG. Average with a reflection.
    def reduce(f, n):
        return cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA)

    gray = cv2.GaussianBlur(lab[..., 0], (5, 5), 0.94)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=0.125)
    mag, ang = cv2.cartToPolar(dx, dy)
    bins = 6
    orientation = np.maximum(
        0,
        1
        - abs(
            (ang[..., None] * (bins / np.pi) - np.arange(bins) + bins / 2) % bins
            - bins / 2
        ),
    )
    gradient = (orientation * mag[..., None]).astype("f")
    flip = [0, 5, 4, 3, 2, 1]
    hist = cv2.calcHist([lab], [0, 1, 2], valid, [5, 8, 8], [0, 256, 60, 196, 60, 196])
    edge = reduce(gradient * m[..., None], 6)
    reflect = edge[:, ::-1, flip]
    occ = reduce(m, 12)
    whole = np.concatenate(
        [
            np.sqrt(f) * unit(arr.ravel())
            for f, arr in [
                (0.32, occ + occ[:, ::-1]),
                (0.32, np.sqrt(hist)),
                (0.36, np.sqrt(edge + reflect)),
            ]
        ]
    )
    # Patches cover the support at reproducible equal-mass intervals, including
    # thin objects. Record the orientation pattern and material at two scales.
    occupancy = reduce(m, 12)
    mass = occupancy.ravel().cumsum()
    idx = np.searchsorted(mass, (np.arange(POINTS) + 0.5) * mass[-1] / POINTS)
    if dense:
        idx = np.arange(144)
    py, px = np.unravel_index(idx, occupancy.shape)
    ys = py * 8 + 4
    xs = px * 8 + 4
    local = []
    for size in (5, 13):
        data = np.concatenate([gradient, lab, lab**2], 2)
        field = cv2.blur(data, (size, size))

        def patch(y, x, field=field, size=size):
            return field[
                (ys + y * size).clip(0, SIDE - 1), (xs + x * size).clip(0, SIDE - 1)
            ]

        mid = patch(0, 0)
        mean = mid[:, 6:9]
        std = np.sqrt(np.maximum(0, mid[:, 9:] - mean**2))
        texture = []
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                s = patch(j, k)
                texture.append(
                    np.concatenate(
                        [s[:, :6], (s[:, 6:7] - mean[:, :1]).clip(-40, 40) * 0.35], 1
                    )
                )
        z = np.stack(texture, 1).reshape(len(idx), 3, 3, 7)
        z = (z + z[:, :, ::-1, flip + [6]]) * 0.5
        z[..., :6] = np.sqrt(np.maximum(0, z[..., :6]))
        z[..., 6] = np.sign(z[..., 6]) * np.sqrt(abs(z[..., 6]))
        local.append(np.sqrt(0.32) * unit(z.reshape(len(idx), -1)))
        color = (mean - np.float32([127, 128, 128])) / np.float32([80, 27, 27])
        local.append(
            np.sqrt(0.18) * unit(np.column_stack([color, std / 28, np.ones(len(idx))]))
        )
    feature = np.concatenate(local, 1)
    assert np.isfinite(feature).all() and np.isfinite(whole).all()
    return whole.astype("f"), feature.astype("f")
