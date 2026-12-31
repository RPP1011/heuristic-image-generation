"""Generate still images from quantized surfaces with a fixed projected support test."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def unpack(xyz, encoding):
    origin, radius, _, features = encoding
    q = np.rint((xyz - origin) * 128 / radius + 127.5)
    ids = np.flatnonzero(((q >= 0) & (q < 256)).all(1))
    xyz = origin + (q[ids] - 127.5) * (radius / 128)
    rgb = features[ids, 0].astype(int) * 256 + features[ids, 1]
    colors = np.column_stack([rgb >> 10, (rgb >> 5) & 31, rgb & 31]) * (255 / 31)
    return ids, xyz, colors, features[ids, 2] >> 5


def render(xyz, encoding, cam, groups, side=128, mode="surface"):
    if mode not in ("surface", "narrow", "wide", "ungated"):
        raise ValueError("unknown support rule")
    _, radius, cameras, _ = encoding
    ids, pts, rgb, tags = unpack(xyz, encoding)
    uv, z = cam.project(pts)
    good = (z > 0) & (uv >= -0.5).all(1) & (uv < 127.5).all(1)
    n = 256
    uv, z, ids, rgb, tags = (a[good] for a in (uv, z, ids, rgb, tags))
    uv = (uv + 0.5) * (n / 128) - 0.5
    x, y = np.rint(uv).astype(int).clip(0, n - 1).T
    pixel = y * n + x
    total = n * n
    depths = np.full(total, np.inf)
    np.minimum.at(depths, pixel, z)
    nearest = np.full(total, len(ids), int)
    np.minimum.at(
        nearest, pixel, np.where(depths[pixel] == z, np.arange(len(ids)), len(ids))
    )
    active = nearest < len(ids)
    if not active.any():
        return np.full((side, side, 3), 232, np.uint8), np.zeros((side, side), bool)
    label = np.zeros(total, int)
    label[active] = groups[ids[nearest[active]]]
    centers = np.stack([c.center for c in cameras])
    sep = np.linalg.norm(centers - cam.center, axis=1)
    cost = (z - depths[pixel]) / (radius / 64) + sep[tags] / max(sep.mean(), 1e-8)
    w = np.exp(-cost) * (groups[ids] == label[pixel])

    def acc(v):
        return np.bincount(pixel, v, minlength=total)

    colors = np.stack([acc(w * c) for c in rgb.T], axis=1) / np.maximum(
        acc(w)[:, None], 1e-12
    )
    dist, idx = distance_transform_edt(~active.reshape(n, n), return_indices=True)
    ii = idx[0] * n + idx[1]
    mask = (dist <= 1.01) & active[ii]
    if mode == "wide":
        mask = (dist <= 2.83) & active[ii]
    if mode in ("surface", "ungated"):
        # Fill small gaps with support on opposite sides, subject to depth and part agreement.
        zbuf = np.where(active[ii], depths[ii], 0)
        group = label[ii]
        covered = np.zeros_like(mask)
        for dx, dy in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            for s in [2, 4, 6, 8]:
                a = np.roll(mask, (s * dy, s * dx), (0, 1))
                b = np.roll(mask, (-s * dy, -s * dx), (0, 1))
                valid = a & b
                for sign in [-1, 1] if mode == "surface" else []:
                    other = np.roll(ii, (sign * s * dy, sign * s * dx), (0, 1))
                    valid &= (label[other] == group) & (
                        np.abs(
                            np.roll(zbuf, (sign * s * dy, sign * s * dx), (0, 1)) - zbuf
                        )
                        < 0.09 * radius
                    )
                if dx:
                    valid[:, :s] = False
                    valid[:, -s:] = False
                if dy:
                    valid[:s] = False
                    valid[-s:] = False
                covered |= valid
        density = cv2.blur(active.reshape(n, n).astype("f"), (9, 9))
        mask = (mask & ((density < 0.32) | (dist == 0))) | covered
        # Close fully enclosed pinholes.
        _, components, stats, _ = cv2.connectedComponentsWithStats(
            (~mask).astype(np.uint8), connectivity=4
        )
        inside = (
            (stats[:, 0] > 0)
            & (stats[:, 1] > 0)
            & (stats[:, 0] + stats[:, 2] < n)
            & (stats[:, 1] + stats[:, 3] < n)
        )
        mask |= inside[components] & (stats[:, 4][components] <= 192)
    canvas = np.full((n, n, 3), 232.0, np.float32)
    # Neighboring depths can screen points visible only through a sampling gap.
    color_map = colors.reshape(n, n, 3).astype("f")
    z_map = depths.reshape(n, n)
    valid = active.reshape(n, n)
    offset = np.min(depths)
    weight = np.exp(-np.clip((z_map - offset) * 18 / radius, 0, 60)) * valid
    weight *= np.sqrt(np.minimum(1, acc(w).reshape(n, n)))
    packed = np.concatenate([color_map, np.ones((n, n, 1))], 2) * weight[:, :, None]
    local = cv2.GaussianBlur(packed, (11, 11), 1.4, borderType=cv2.BORDER_CONSTANT)
    interpolated = local[:, :, :3] / np.maximum(local[:, :, 3:], 1e-40)
    empty = local[:, :, 3] == 0
    interpolated[empty] = colors[ii[empty]]
    canvas[mask] = interpolated[mask]
    if side != n:
        canvas = cv2.resize(canvas, (side, side), interpolation=cv2.INTER_AREA)
        mask = (
            cv2.resize(mask.astype("f"), (side, side), interpolation=cv2.INTER_AREA)
            >= 0.5
        )
    return np.rint(canvas).clip(0, 255).astype("uint8"), mask
