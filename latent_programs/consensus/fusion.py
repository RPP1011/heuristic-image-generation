"""Estimate shape with ordered meshes, then combine light and detail at three scales."""

import numpy as np

from contours.fit import XY, register
from elastic.fit import align, constrain
from quality.fit import blur

LOW = np.float32([0.54, 0.27, 0.19])
SHAPE = np.float32([0.62, 0.22, 0.16])
Q = 4096


def triangles(grids):
    # The two triangles sharing the upper-right to lower-left diagonal.
    u = np.diff(grids, axis=2)
    v = np.diff(grids, axis=1)

    def det(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    return np.stack([det(u[:, :-1], v[:, :, :-1]), det(u[:, 1:], v[:, :, 1:])])


def geometry(group):
    (_, _, context), dense = register(group, return_maps=True)
    delta = dense - XY
    nodes, moves = constrain(delta - 0.72 * delta[:1])
    maps = moves + XY
    assert triangles(maps).min() > 0
    return align(group, moves, context), maps, nodes, dense


def registered(group):
    return geometry(group)[0]


def mix(field, weights):
    return np.einsum("ihwc,ihw->hwc", field, weights)


def quantize(weights):
    n = np.rint(weights * Q).astype("i4")
    n[0] = Q - n[1:].sum(0)
    assert n.min() > 0 and n.max() <= 0.65 * Q
    return n.astype("uint16")


def fuse(rgb):
    """At each scale favor the signed edge pattern of the first structural view.

    Relative energy discounts strong incompatible secondary contours. A floor on
    the responses and a fixed convex mixture keep every observation involved.
    """
    coarse = np.stack([blur(v, 8.0) for v in rgb])
    q = [quantize(np.broadcast_to(LOW[:, None, None], rgb.shape[:3]))]
    result = mix(coarse, q[0] / np.float32(Q))
    for finer, radius in [(np.stack([blur(v, 1.8) for v in rgb]), 4.0), (rgb, 1.2)]:
        band = finer - coarse
        gray = band.mean(3)

        def smooth(a, radius=radius):
            return np.stack([blur(v, radius) for v in a])

        power = smooth(gray**2)
        cross = smooth(gray * gray[:1])
        agree = (cross + 12) / np.sqrt((power + 12) * (power[:1] + 12))
        strength = np.minimum(1, np.sqrt((power[:1] + 15) / (power + 15)))
        similar = 0.14 + 0.86 * np.square(np.maximum(0, agree)) * strength
        base = np.float32([0.60, 0.24, 0.16])[:, None, None]
        w = base * similar
        # The first view's contribution is always below .65. Of the remaining
        # two, assign more mass to the one with matching detail.
        a = 0.54 + 0.10 * (1 - 0.5 * (similar[1] + similar[2]))
        b = w[1] / (w[1] + w[2])
        coeff = quantize(np.stack([a, (1 - a) * b, (1 - a) * (1 - b)]))
        q.append(coeff)
        weights = coeff / np.float32(Q)
        detail = mix(band, weights)
        # A bounded local gain compensates for attenuation of matching detail.
        energy = (power * weights).sum(0)
        scale = np.sqrt((energy + 20) / (blur(detail.mean(2) ** 2, radius) + 20)).clip(
            0.94, 1.35
        )
        result += detail * scale[..., None]
        coarse = finer
    return result.clip(0, 255), np.stack(q)


def silhouette(signed):
    # Bounded logistic evidence prevents two distant contours from
    # canceling a thin feature in the primary view.
    p = np.einsum("i,ihw->hw", SHAPE, np.tanh(signed / 4.5))
    return np.clip(0.5 + p * 1.45, 0, 1)
