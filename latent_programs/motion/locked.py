"""Recolor stereo points with visibility and interpolation fixed before editing."""

import cv2
import numpy as np

from . import resolve, view3d
from .program import colors


def _prepare(cloud, origin, radius, cameras, target):
    # Mirror resolve.render up to the first pass. Only the original RGB5 values
    # influence the local consistency test. Source IDs remain in cloud order.
    pts = origin + (cloud[:, :3].astype("f") - 127.5) * (radius / 128)
    xy, z = target.project(pts)
    keep = (z > 0) & (xy >= 0).all(-1) & (xy < 127).all(-1)
    if not keep.any():
        raise ValueError("no points project into the query camera")
    xy, z = xy[keep], z[keep] / radius
    codes = colors(cloud[keep])
    rgb = codes.astype("f") * (255 / 31)
    source = cloud[keep, 5] >> 5
    confidence = (cloud[keep, 5] & 31).astype("f") / 31

    def unit(vectors):
        return vectors / np.maximum(
            np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8
        )

    centers = np.stack([c.center for c in cameras])
    distance = np.linalg.norm(centers - target.center, axis=1) / radius
    rays = unit(pts[keep] - target.center)
    observed = unit(pts[keep] - centers[source])
    chord = np.linalg.norm(rays - observed, axis=1)
    proximity = np.exp(5 * distance.min() - distance[source] - 4 * chord)
    weight = proximity * (0.15 + confidence**2) * np.exp(1 - z)

    ones = np.ones_like(z)
    first = resolve._splat(xy, np.column_stack([rgb, z, z * z, ones]) * weight[:, None])
    smooth = cv2.GaussianBlur(first, (0, 0), 1.6)
    moments = view3d._sample(smooth, xy[None])[0]
    avg = moments[:, :-1] / np.maximum(moments[:, -1:], 1e-12)
    scale = np.sqrt(0.02**2 + np.maximum(0, avg[:, 4] - avg[:, 3] ** 2))
    dz = (z - avg[:, 3]) / scale
    err = np.abs(rgb - avg[:, :3]).mean(1)
    weight *= np.exp(-0.5 * np.minimum(5, dz * dz)) / (1 + 0.5 * (err / 40) ** 2)
    pix = resolve._splat(xy, np.column_stack([rgb, ones]) * weight[:, None])
    return keep, xy, codes, weight, pix


def _guide(image):
    """Freeze the final 7-pixel bilateral footprint of the unedited image.

    OpenCV's float RGB bilateral kernel uses L1 color distance, a circular
    footprint and reflected borders. Evaluate the Gaussian directly for deltas.
    """
    h, w = image.shape[:2]
    padded = np.pad(image, ((3, 3), (3, 3), (0, 0)), mode="reflect")
    kernel = []
    total = np.zeros((h, w, 1), np.float32)
    for y in range(-3, 4):
        for x in range(-3, 4):
            r2 = x * x + y * y
            if r2 > 9:
                continue
            region = np.s_[3 + y : 3 + y + h, 3 + x : 3 + x + w]
            diff = np.abs(padded[region] - image).sum(axis=2, keepdims=True)
            weight = np.exp(-0.5 * (r2 / 2**2 + (diff / 60) ** 2))
            kernel.append((region, weight))
            total += weight
    return [(region, weight / total) for region, weight in kernel]


def _apply(kernel, delta):
    output = np.zeros_like(delta)
    padded = np.pad(delta, ((3, 3), (3, 3), (0, 0)), mode="reflect")
    for region, weight in kernel:
        output += weight * padded[region]
    return output


def _bytes(image):
    return np.rint(image.clip(0, 255)).astype(np.uint8)


def draw(
    cloud, origin, radius, cameras, target, selections, tint=(20, -18, 6), *, gain=None
):
    """Return the resolve baseline and one independent image per selection.

    Each selection contains original integer point indices. Duplicate IDs
    receive one saturated RGB5 addition. Points outside the camera have no
    effect. A camera missing the entire cloud raises ValueError as in resolve.
    Optional nonnegative per-code gains are applied to base and edits alike.
    """
    tint = np.asarray(tint, dtype=float)
    if tint.shape != (3,) or not np.isfinite(tint).all():
        raise ValueError("Expected three finite RGB5 offsets")
    keep, xy, codes, weight, pix = _prepare(cloud, origin, radius, cameras, target)
    if gain is not None:
        gain = np.asarray(gain, dtype="f")
        if (
            gain.shape != (len(cloud),)
            or not np.isfinite(gain).all()
            or (gain < 0).any()
        ):
            raise ValueError("Expected finite nonnegative gain per code")
        weight = weight * gain[keep]
        if not weight.any():
            raise ValueError("All projected weights suppressed")
        rgb = codes.astype("f") * (255 / 31)
        pix = resolve._splat(
            xy, np.column_stack([rgb, np.ones_like(weight)]) * weight[:, None]
        )
    raw = resolve._interpolate(pix, 1.35, 0.0002)
    baseline = cv2.bilateralFilter(raw.astype("f"), 7, 60, 2)
    base = _bytes(baseline)
    mapping = np.full(len(cloud), -1, int)
    mapping[keep] = np.arange(len(codes))
    tinted = np.rint(codes + tint).clip(0, 31)
    changes = tinted.astype("f") * (255 / 31) - codes.astype("f") * (255 / 31)
    kernel = None
    edited = []
    for selection in selections:
        ids = np.asarray(selection)
        if (
            ids.ndim != 1
            or (ids.size and ids.dtype.kind not in "iu")
            or np.any(ids < 0)
            or np.any(ids >= len(cloud))
        ):
            raise ValueError("Expected original point indices")
        active = np.unique(mapping[ids.astype(int, copy=False)])
        active = active[active >= 0]
        if not np.any(changes[active]):
            edited.append(base.copy())
            continue
        if kernel is None:
            kernel = _guide(raw)
        # The last channel alone determines all multiscale mixing factors.
        # Reuse it verbatim and splat only the change in weighted color.
        rgb = resolve._splat(xy[active], changes[active] * weight[active, None])
        delta = resolve._interpolate(np.dstack([rgb, pix[:, :, 3]]), 1.35, 0.0002)
        edited.append(_bytes(baseline + _apply(kernel, delta)))
    return base, edited
