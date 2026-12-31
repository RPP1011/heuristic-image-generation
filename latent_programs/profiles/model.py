"""An outline in normalized object coordinates and predictors from three observations."""

import json
from functools import lru_cache

import cv2
import numpy as np

from .data import ROOT

N = 48
MARGIN = 1.16
SCALE = 65536
X, Y = (np.indices((N, N), dtype="f")[::-1] + 0.5 - N / 2) * (2 * MARGIN / N)
ACTIVE = np.maximum(abs(X), abs(Y)) <= 1.0
COLUMNS = [
    "bias",
    "x2",
    "y2",
    "radius",
    "xy",
    "y",
    "y_radial",
    "mean",
    "agreement",
    "edge",
    "blur",
    "distance",
    "aspect",
    "area",
    "height",
    "width",
    "mean_aspect",
    "x_aspect",
    "y_aspect",
    "size_x",
    "size_y",
    "radius_area",
    "spread_x",
    "spread_y",
    "agreement_radius",
    "center",
    "sides",
    "vertical",
    "horizontal",
]


def normalize(mask):
    # Use isotropic scale. No target box or image metadata required.
    a = (mask >= 0.5).astype("uint8")
    x, y, w, h = cv2.boundingRect(a)
    if not w or not h:
        raise ValueError("empty outline")
    q = 4 * N
    factor = q / (MARGIN * max(w, h))
    affine = np.float32(
        [
            [factor, 0, (q - 1) / 2 - factor * (x + (w - 1) / 2)],
            [0, factor, (q - 1) / 2 - factor * (y + (h - 1) / 2)],
        ]
    )
    full = cv2.warpAffine(a.astype("f"), affine, (q, q), flags=cv2.INTER_NEAREST)
    return cv2.resize(full, (N, N), interpolation=cv2.INTER_AREA)


def reflect(a):
    return (a + a[..., ::-1]) * 0.5


def features(triple):
    assert triple.shape == (3, N, N)
    m = triple.mean(0)
    area = m.mean()
    # Marginal extent measured on soft occupancy. Allow disjoint components.
    width = triple.max(1).mean()
    height = triple.max(2).mean()
    shape = width - height
    blur = cv2.GaussianBlur(m, (0, 0), 3.0)

    def sdf(a):
        b = (a >= 0.5).astype("uint8")
        return cv2.distanceTransform(b, cv2.DIST_L2, 5) - cv2.distanceTransform(
            1 - b, cv2.DIST_L2, 5
        )

    distance = np.mean([np.tanh(sdf(t) / 7) for t in triple], 0)
    u = abs(X)
    v = abs(Y)
    r = np.hypot(u, v)
    a = triple.std(0)
    data = [
        1,
        X**2,
        Y**2,
        r,
        u * v,
        Y,
        Y * r,
        m,
        triple.min(0),
        triple.max(0),
        blur,
        distance,
        shape,
        area,
        height,
        width,
        m * shape,
        u * shape,
        v * shape,
        width * u,
        height * v,
        r * area,
        u * a,
        v * a,
        r * triple.min(0),
        np.exp(-5 * r * r),
        np.maximum(u, v),
        np.broadcast_to(m.mean(1)[:, None], m.shape),
        np.broadcast_to(m.mean(0)[None], m.shape),
    ]
    assert len(data) == len(COLUMNS)
    return np.stack(np.broadcast_arrays(*data), axis=-1).astype("f")


@lru_cache(maxsize=1)
def coefficients():
    p = json.loads((ROOT / "weights.json").read_bytes())
    assert p["columns"] == COLUMNS and p["scale"] == SCALE
    return np.asarray(p["beta"], dtype="f") / SCALE


def forecast(triple):
    return (features(triple) @ coefficients()).clip(0, 1) * ACTIVE
