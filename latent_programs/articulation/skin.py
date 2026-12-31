"""Transport the decoded foreground through a joint-local, piecewise rigid map."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

BONES = (7, 8, 9, 10, 13, 14, 15, 16)
PARENTS = {7: 0, 8: 0, 9: 7, 10: 8, 13: 0, 14: 0, 15: 13, 16: 14}


def rotate_xy(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack((xy[:, 0] * c - xy[:, 1] * s, xy[:, 0] * s + xy[:, 1] * c))


def transform(source, target, i):
    """Map the original bone's axis into its target direction about the new root."""
    a, b = source[i - 2, :2], target[i - 2, :2]
    if min(source[[i - 2, i], 2]) <= 0:
        return 0.0, np.zeros(2)
    u, v = source[i, :2] - a, target[i, :2] - b
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1.0e-7:
        return 0.0, b - a
    angle = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)
    return angle, b - rotate_xy(a[None], angle)[0]


def transport(owner, source, target, smooth=True):
    """For each foreground sample return its original indices and new xy position."""
    y, x = np.where(owner >= 0)
    xy = np.column_stack((x + 0.5, y + 0.5))
    labels = owner[y, x]
    out = xy.copy()
    transforms = {0: (0.0, np.zeros(2))}
    moving = set()
    for k in BONES:
        angle, offset = transforms[k] = transform(source, target, k)
        if abs(angle) < 1e-8 and np.linalg.norm(offset) < 1e-7:
            continue
        moving.add(k)
        ids = labels == k
        out[ids] = rotate_xy(xy[ids], angle) + offset
    if smooth and moving:
        # Adjacent parent and child share the same pivot. Blend rotations
        # around it only near that joint. Do not mix colors across the seam.
        sigma = max(1.0, max(owner.shape) * 0.016)
        mass = {}
        winner = np.zeros(len(x))
        for k in BONES:
            parent = PARENTS[k]
            if k not in moving and parent not in moving:
                continue
            if min(source[[k - 2, k], 2]) <= 0:
                continue
            a = transforms[parent][0]
            b = transforms[k][0]
            delta = np.arctan2(np.sin(b - a), np.cos(b - a))
            if abs(delta) < 1e-8:
                continue
            for idx in (k, parent):
                if idx not in mass:
                    mass[idx] = gaussian_filter((owner == idx).astype(float), sigma)[
                        y, x
                    ]
            total = mass[k] + mass[parent]
            weight = mass[k] / np.maximum(1.0e-12, total)
            pivot = source[k - 2, :2]
            dist = np.linalg.norm(xy - pivot, axis=1)
            length = np.linalg.norm(source[k, :2] - pivot)
            gate = np.clip(
                2.0 - dist / max(2 * sigma, min(5 * sigma, 0.48 * length)), 0, 1
            )
            strength = gate * np.minimum(weight, 1 - weight)
            use = ((labels == k) | (labels == parent)) & (strength > winner)
            if not use.any():
                continue
            winner[use] = strength[use]
            amount = weight[use] * gate[use] + (1 - gate[use]) * (labels[use] == k)
            out[use] = (
                rotate_xy(xy[use] - pivot, a + amount * delta) + target[k - 2, :2]
            )
    return y, x, out, moving


def reinforce(canvas, owner, y, x, at, pixels):
    """Densify stretched foreground edges behind the original samples.

    Follow only short four-neighbor edges, never fill a whole silhouette hole.
    Stops at 3 pixels to avoid bridging surfaces that moved independently.
    """
    lookup = np.full(owner.shape, -1, int)
    lookup[y, x] = np.arange(len(x))
    h, w = canvas.shape[:2]
    for grid in (lookup, lookup.T):
        i, j = grid[1:], grid[:-1]
        select = (i >= 0) & (j >= 0)
        i, j = i[select], j[select]
        length = ((at[i] - at[j]) ** 2).sum(1)
        stretch = (length > 1.02**2) & (length <= 3**2)
        if not stretch.any():
            continue
        i, j = i[stretch], j[stretch]
        rgb = (pixels[y[i], x[i], :3].astype(float) + pixels[y[j], x[j], :3]) / 2
        m = (at[i] + at[j]) / 2
        origin = np.floor(m).astype(int)
        u, v = (m - origin).T
        extra = np.zeros((w * h, 4))
        for dx, dy, weight in (
            (0, 0, (1 - u) * (1 - v)),
            (1, 0, u * (1 - v)),
            (0, 1, (1 - u) * v),
            (1, 1, u * v),
        ):
            valid = (weight > 0) & (origin[:, 0] + dx < w) & (origin[:, 1] + dy < h)
            dst = (origin[valid, 1] + dy) * w + origin[valid, 0] + dx
            extra[:, 3] += np.bincount(dst, weight[valid], minlength=w * h)
            for c in range(3):
                extra[:, c] += np.bincount(
                    dst, weight[valid] * rgb[valid, c], minlength=w * h
                )
        base = canvas.reshape(-1, 4)
        ids = (extra[:, 3] > 0) & (base[:, 3] < 1)
        delta = np.minimum(1 - base[ids, 3], extra[ids, 3])
        base[ids, :3] += extra[ids, :3] * (delta / extra[ids, 3])[:, None]
        base[ids, 3] += delta


def deform(image, owner, source, target, smooth=True):
    """Splat rotated samples to a tightly bounded RGBA grid, keeping source origin."""
    pixels = np.asarray(image)
    if pixels.shape != (*owner.shape, 4) or not np.array_equal(
        pixels[..., 3] > 0, owner >= 0
    ):
        raise ValueError("partition must cover exactly the decoded foreground")
    source, target = (np.asarray(p, float) for p in (source, target))
    if (
        source.shape != (17, 3)
        or target.shape != (17, 3)
        or not np.isfinite(target).all()
    ):
        raise ValueError("invalid pose")
    y, x, out, moving = transport(owner, source, target, smooth)
    if not moving or not len(x):
        return image.copy(), (0, 0)
    offset = np.minimum(0, np.floor(out.min(0) - 0.5)).astype(int)
    w, h = np.maximum(image.size, np.ceil(out.max(0) + 0.5)).astype(int) - offset
    if w * h > 36 * owner.size:
        raise ValueError("edit exceeds the supported canvas")
    at = out - offset - 0.5
    base = np.floor(at).astype(int)
    u, v = (at - base).T
    labels = owner[y, x]
    # Draw static material before displaced material. Overlaps within each
    # group use a normalized weighted sum. Background never supplies texture.
    canvas = np.zeros((h * w, 4), float)
    front = np.isin(labels, list(moving))
    for select in (~front, front):
        if not select.any():
            continue
        rgb = pixels[y[select], x[select], :3].astype(float)
        z = base[select]
        layer = np.zeros_like(canvas)
        for dx, dy, weight in (
            (0, 0, (1 - u) * (1 - v)),
            (1, 0, u * (1 - v)),
            (0, 1, (1 - u) * v),
            (1, 1, u * v),
        ):
            amount = weight[select]
            valid = (amount > 0) & (z[:, 0] + dx < w) & (z[:, 1] + dy < h)
            dst = (z[valid, 1] + dy) * w + z[valid, 0] + dx
            layer[:, 3] += np.bincount(dst, amount[valid], minlength=w * h)
            for c in range(3):
                layer[:, c] += np.bincount(
                    dst, amount[valid] * rgb[valid, c], minlength=w * h
                )
        alpha = np.minimum(1, layer[:, 3:4])
        # Combine sub-pixel edge coverage without opening a crack at a join.
        keep = np.minimum(canvas[:, 3:4], 1 - alpha)
        layer[:, :3] *= alpha / np.maximum(layer[:, 3:4], 1.0e-12)
        canvas[:, :3] *= keep / np.maximum(canvas[:, 3:4], 1.0e-12)
        canvas[:, :3] += layer[:, :3]
        canvas[:, 3:4] = keep + alpha
    if smooth:
        reinforce(canvas.reshape(h, w, 4), owner, y, x, at, pixels)
    canvas[:, :3] /= np.maximum(canvas[:, 3:4], 1.0e-12)
    canvas[:, 3] *= 255
    return Image.fromarray(
        np.rint(canvas.clip(0, 255)).astype(np.uint8).reshape(h, w, 4)
    ), tuple(map(int, offset))
