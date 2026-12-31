"""Calibrated RGB-only multi-view stereo with edge-sensitive path costs."""

import cv2
import numpy as np

from motion import view3d as v


def regularize(cost, image):
    """Sum truncated path costs along four scan directions on a depth lattice."""
    total = cost.copy()
    for transpose in (False, True):
        for stride in (1, -1):

            def rows(x, transpose=transpose, stride=stride):
                return (x.swapaxes(0, 1) if transpose else x)[::stride]

            rgb, local, out = map(rows, (image, cost, total))
            across = np.mean(np.abs(np.diff(rgb, axis=0)), axis=-1)
            cap = 4 + 32 / (1 + (across / 22) ** 2)
            prev = local[0]
            for y in range(1, len(local)):
                norm = prev - np.min(prev, axis=1, keepdims=True)
                transition = np.minimum(norm, cap[y - 1, :, None])
                transition[:, 1:] = np.minimum(transition[:, 1:], norm[:, :-1] + 4)
                transition[:, :-1] = np.minimum(transition[:, :-1], norm[:, 1:] + 4)
                out[y] += 0.35 * transition
                prev = local[y] + transition
    return total


def sweep(images, cameras, i, origin, radius):
    cam = cameras[i]
    axial = (origin - cam.center) @ cam.rotation[:, 2]
    offsets = np.r_[
        np.linspace(-0.4, -0.20, 9, endpoint=False),
        np.linspace(-0.2, 0.2, 49),
        np.linspace(0.22, 0.9, 20),
    ].astype("f")
    planes = axial + offsets * radius
    pix = v.PIXELS[1::2, 1::2]
    rays = cam.rays(pix)
    points = cam.center + rays[None] * planes[:, None, None, None]
    base = images[i, 1::2, 1::2]
    best = np.full(points.shape[:-1], 90, np.float32)
    second = best.copy()
    for j in [k for k in v._neighbors(cameras, cam) if k != i][:4]:
        xy, z = cameras[j].project(points)
        sampled = v._sample(images[j], xy).reshape(points.shape)
        delta = np.abs(sampled - base).mean(axis=-1)
        valid = (
            (z > 0)
            & (xy[..., 0] >= 0)
            & (xy[..., 0] <= 127)
            & (xy[..., 1] >= 0)
            & (xy[..., 1] <= 127)
        )
        cost = np.where(valid, np.minimum(delta, 60), 90).astype("f")
        patches = cv2.blur(np.moveaxis(cost, 0, -1), (3, 3)).transpose(2, 0, 1)
        cost = 0.60 * cost + 0.40 * patches
        second = np.minimum(second, np.maximum(best, cost))
        best = np.minimum(best, cost)
    evidence = np.moveaxis(0.80 * best + 0.20 * second, 0, -1).copy()
    local = evidence + 7 * np.abs(offsets)
    total = regularize(local, base)
    selected = total.argmin(axis=2)
    match = np.take_along_axis(evidence, selected[..., None], axis=2)[..., 0]
    return planes[selected], match


def reconstruct(rgb, cameras):
    if len(cameras) != 8 or rgb.shape != (8, 128, 128, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected eight 128 by 128 RGB byte frames and cameras")
    origin, radius = v.frame(cameras)
    images = rgb.astype("f")
    depths, costs = zip(
        *(sweep(images, cameras, i, origin, radius) for i in range(8)), strict=True
    )
    positions, weights = [], []
    for i, cam in enumerate(cameras):
        rays = cam.rays(v.PIXELS[1::2, 1::2])
        pt = cam.center + rays * depths[i][..., None]
        agreement = np.zeros_like(depths[i])
        for j, other in enumerate(cameras):
            if i == j:
                continue
            xy, z = other.project(pt)
            estimate = v._sample(depths[j], (xy - 1) / 2)
            diff = np.abs(v._sample(images[j], xy) - images[i, 1::2, 1::2]).mean(-1)
            valid = (z > 0) & (xy >= 0).all(-1) & (xy < 128).all(-1)
            agreement += valid * (np.abs(estimate - z) < 0.025 * radius) * (diff < 28)
        quality = np.exp(-costs[i] / 32) * (0.25 + 0.75 * np.minimum(agreement / 2, 1))
        weights.append(quality)
        positions.append(pt)
    colors = images[:, 1::2, 1::2].reshape(-1, 3)
    views = np.repeat(np.arange(8), 64 * 64)
    cloud = v._pack(
        np.reshape(positions, (-1, 3)), colors, views, np.ravel(weights), origin, radius
    )
    return cloud, origin, radius
