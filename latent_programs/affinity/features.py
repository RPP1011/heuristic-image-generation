"""Static evidence for binding two sites. No flow, language or pointer is read here."""

import cv2
import numpy as np

from assemblies.relations import dictionary

NAMES = [
    "light",
    "chroma",
    "regional light",
    "regional chroma",
    "texture",
    "motif overlap",
    "contour peak",
    "contour mean",
    "contour excess",
    "regional peak",
    "regional mean",
    "regional excess",
]


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def motifs(gray):
    # Distribution of recurring signed patterns near each query point.
    h, w = gray.shape
    patches = cv2.copyMakeBorder(gray, 1, 2, 1, 2, cv2.BORDER_REFLECT_101)
    patches = np.lib.stride_tricks.sliding_window_view(patches, (4, 4))[::2, ::2]
    patches = patches.reshape(-1, 16)
    values = (patches - patches.mean(1, keepdims=True)) @ dictionary().T / 16
    which = values.argmax(1)
    which[values.max(1) < 3] = 64
    hist = np.eye(65, dtype="f")[which].reshape((h + 1) // 2, (w + 1) // 2, 65)
    smooth = cv2.boxFilter(hist, -1, (7, 7))
    return np.sqrt(smooth)


def describe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype("f")
    lab[:, :, 1:] *= 1.65
    gray = lab[:, :, 0]
    texture = np.log1p(np.sqrt(blur((gray - blur(gray, 1.6)) ** 2, 2)))
    return blur(lab, 0.85), blur(lab, 3), texture, motifs(gray)


def norm(x):
    return np.sqrt(np.sum(x * x, axis=-1))


def pair_features(field, a, b):
    # Integer pixel centers, xy order. Endpoints and the intervening
    # path enter separately, so they can be tested with matched controls.
    small, large, texture, hist = field
    p, q = tuple(a.T[::-1]), tuple(b.T[::-1])
    cols = []
    for plane in [small, large]:
        d = plane[p] - plane[q]
        cols.extend([np.log1p(abs(d[:, 0]) / 8), np.log1p(norm(d[:, 1:]) / 7)])
    cols.append(abs(texture[p] - texture[q]))
    left = hist[a[:, 1] // 2, a[:, 0] // 2]
    right = hist[b[:, 1] // 2, b[:, 0] // 2]
    cols.append(np.einsum("ij,ij->i", left, right))
    # Eight equal steps. Excess variation is zero along a straight color
    # gradient and high when a path exits and re-enters similar regions.
    line = (
        a[:, None, :] * 8
        + (b - a)[:, None, :] * np.arange(9, dtype="i4")[None, :, None]
        + 4
    ) // 8
    for plane in [small, large]:
        trace = plane[line[:, :, 1], line[:, :, 0]]
        steps = norm(np.diff(trace, axis=1))
        excess = np.maximum(0, steps.sum(1) - norm(trace[:, 0] - trace[:, -1]))
        cols.extend(
            [
                np.log1p(steps.max(1) / 9),
                np.log1p(steps.mean(1) / 7),
                np.log1p(excess / 24),
            ]
        )
    return np.column_stack(cols)


def response(x, model):
    return (
        x[:, : len(model["weights"])] @ np.array(model["weights"], dtype="f") / 4096
        + model["bias"] / 4096
    )
