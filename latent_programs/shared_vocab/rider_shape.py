"""Front wheel, steering fork and adjoining chassis in oblique vehicle views."""

import cv2 as cv
import numpy as np


def _templates():
    for r in (7, 9, 11, 13, 15, 17):
        s = round(1.32 * r)
        y, x = np.mgrid[-3 : s + 1, -s : s + 1]
        d = np.hypot(x, y) / r
        kernel = np.zeros_like(d)
        for z, width, weight in (
            (0.9, 0.09, -1),
            (0.65, 0.11, 0.48),
            (1.17, 0.1, 0.52),
        ):
            shell = np.exp(-0.5 * ((d - z) / width) ** 2) * (y >= -1)
            kernel += weight * shell / shell.sum()
        yield r, s, kernel.astype("f")


_KERNELS = tuple(_templates())


def _arcs(gray):
    """Use the lower half of a dark annulus to tolerate wheel covers."""
    h, w = gray.shape
    rough = []
    for scale, frame in (
        (1, gray),
        (2, cv.resize(gray, ((w + 1) // 2, (h + 1) // 2), interpolation=cv.INTER_AREA)),
    ):
        a = cv.copyMakeBorder(frame.astype("f"), 0, 9, 8, 8, cv.BORDER_REPLICATE)
        for r, s, k in _KERNELS:
            if frame.shape[0] < 2.3 * r or frame.shape[1] < 2 * r:
                break
            field = cv.matchTemplate(a, k, cv.TM_CCORR)
            peaks = (field > 22) & (cv.dilate(field, np.ones((7, 7), "u1")) == field)
            y, x = np.where(peaks)
            for v, u, z in zip(y.tolist(), x.tolist(), field[y, x].tolist()):
                cx = (u + s - 7.5) * scale
                cy = (v + 3.5) * scale
                rad = r * scale
                if rad * 1.4 < cy < h - 0.8 * rad:
                    rough.append((z, cx, cy, rad))
    keep = []
    for z, x, y, r in sorted(rough, reverse=True):
        if any((x - u) ** 2 + (y - v) ** 2 < (0.65 * r) ** 2 for _, u, v, _ in keep):
            continue
        keep.append((z, x, y, r))
        if len(keep) >= 16:
            break
    return np.asarray(keep, dtype="f").reshape(-1, 4)


def _sample(gray, a, b):
    a, b = np.broadcast_arrays(a, b)
    return cv.remap(
        gray.astype("f"),
        (a - 0.5).reshape(-1, a.shape[-1]).astype("f"),
        (b - 0.5).reshape(-1, a.shape[-1]).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(a.shape)


def _features(gray, arcs):
    """Measure tire continuity, radial variation and shaft contrast."""
    _z, x, y, r = arcs.T[:, :, None, None]
    t = np.linspace(-0.15, np.pi + 0.15, 31)
    radii = np.arange(0.45, 1.36, 0.05)[:, None]
    ray = _sample(gray, x + r * np.cos(t) * radii, y + r * np.sin(t) * radii)
    tire = ray[:, 7:13].min(1)
    inside = ray[:, 1:6].mean(1)
    outside = ray[:, 14:].mean(1)
    support = np.minimum(inside - tire, outside - tire)
    lower = (support > 22).mean(1)
    block = np.clip(support, -20, 65).mean(1)
    arc = np.clip(outside - tire, -20, 65).mean(1)
    radial = np.std(ray[:, 7:13].argmin(1), axis=1)
    contrast = tire.mean(1)
    # Measure a pair of edges extending from a hub along a shared tilt.
    slopes = np.linspace(-0.56, 0.56, 19)[:, None]
    v = np.linspace(0.1, 2.35, 30)
    px = x + r * slopes * v
    py = y - r * v
    axial = _sample(gray, px, py)
    standoff = np.maximum(2.5, 0.175 * r)
    left = _sample(gray, px - standoff, py)
    right = _sample(gray, px + standoff, py)
    fork = np.minimum(axial - left, axial - right)
    shaft = np.clip(fork, -24, 60)
    strength = shaft.mean(2)
    j = strength.argmax(1)
    i = np.arange(len(arcs))
    line = strength[i, j]
    cover = (fork[i, j] > 10).mean(1)
    bright = np.maximum(axial[i, j, :13].mean(1), axial[i, j, 13:].mean(1))
    return np.column_stack(
        (arcs, lower, block, arc, radial, contrast, line, cover, bright, slopes[j, 0])
    )


def _credible(f):
    z, _x, _y, r, low, block, arc, jitter, tire, line, cover, _bright, _s = f.T
    return (
        (z > 40)
        & (r >= 10)
        & (low > 0.65)
        & (block > 31)
        & (arc > 37)
        & (line > 11)
        & (cover > 0.45)
        & (jitter < 1.4)
        & (tire < 98)
    )


def _body(g, row):
    z, x, y, r, _low, _block, _arc, jitter, tire, _line, _cover, _bright, s = row
    # A shaft ending in a supported arc needs a smooth run of road below it.
    floor = _sample(
        g,
        x + r * np.linspace(-1.2, 1.2, 28),
        y + r * np.arange(1.1, 1.45, 0.06)[:, None],
    )
    if np.abs(np.diff(floor, axis=1)).mean() > 14:
        return
    # Search for a projecting chassis on either side. A compact dense
    # metallic frame has substantial contrast and interior edge texture.
    offsets = np.arange(0.6, 5.85, 0.15)
    ys = np.arange(-2.1, 0.85, 0.15)[:, None]
    directions = []
    for d in (-1, 1):
        xx = x + d * r * offsets
        m = (xx > 0) & (xx < g.shape[1])
        if not m.any():
            continue
        patch = _sample(g, xx[m], y + r * ys)
        t = np.abs(np.diff(patch, axis=0)).mean(0)
        dark = np.percentile(patch, 20, axis=0)
        mass = ((dark < 85) & (t > 10)).sum()
        directions.append((mass / len(t) + 0.35 * d * s, d, dark, t))
    if not directions:
        return
    _, d, dark, t = max(directions, key=lambda v: v[0])
    if len(t) < 6:
        # Cropped end of row. Shaft must lead out toward the absent frame.
        if d * s < 0.32 or z < 45 or tire > 55 or jitter > 1.35:
            return
        return d, min(1.4, (x if d < 0 else g.shape[1] - x) / r), 0.4
    if dark.mean() > 85 or t.mean() < 16:
        return
    # Grow the seat and power unit to a sustained end of the material.
    gaps = np.where(np.convolve((dark > 95) | (t < 9), np.ones(4), mode="valid") >= 3)[
        0
    ]
    length = offsets[gaps[0] + 1] if len(gaps) else offsets[len(t) - 1]
    if length < 1.5:
        return
    # The road has fewer edges than the engine above it. Find their
    # boundary by following several possible slopes toward the rear.
    slopes = np.arange(0, 0.55, 0.1)[:, None]
    u = offsets[(offsets >= 1.05) & (offsets <= length)]
    v = np.arange(0.15, 1.1, 0.1)[:, None, None]
    base = y - r * u * slopes

    def texture(height):
        patch = _sample(g, x + d * r * u, base + height * r)
        return np.abs(np.diff(patch, axis=2)).mean((0, 2))

    weights = texture(-v) - texture(v)
    slope = float(slopes[weights.argmax(), 0])
    return d, float(length), slope


def _outline(gray, row, d, length, slope):
    _z, x, y, r, _low, _block, _arc, _jitter, _tire, _line, _cover, _bright, s = row
    # Off-axis views foreshorten the rear and raise its contact.
    # A tall screen or upright fairing can extend above the tank.
    t = np.arange(2.6, 4.3, 0.2)
    column = _sample(
        gray, x + s * r * t + r * np.linspace(-0.24, 0.24, 13)[:, None], y - r * t
    )
    tower = (column.std(0) > 45).sum() >= 5
    top = 2.6 + min(0.6, slope * 2)
    rise = 1.6 if tower else 0.0
    if tower:
        slope += 0.14
    path = np.array(
        [
            [-0.58, -1.2],
            [s * d * (top + rise) - 0.45, -top - rise],
            [max(0.55, s * d * top + 0.2), -top - rise * 0.8 - 0.25],
            [length * 0.58, -top - 0.4 * slope * length - rise * 0.3],
            [length * 0.92, -top - 0.6 * slope * length],
            [length, -1.4 - slope * length],
            [length - 0.15, 0.46 - slope * length],
            [length * 0.72, 0.65 - slope * length],
            [1, 0.12],
            [0.45, 0.1],
            [-0.12, 0.08],
        ]
    )
    path = (path * [d, 1]) * r + [x, y]
    a = np.arange(12) * np.pi / 6
    wheel = np.column_stack([x + np.cos(a) * r, y + np.sin(a) * r])
    return [
        ("motorcycle", np.clip(path / gray.shape[::-1], 0, 1)),
        ("wheel", np.clip(wheel / gray.shape[::-1], 0, 1)),
    ]


def detect(gray, image=None):
    """Return a separate normalized chassis and wheel in each proposal."""
    arcs = _arcs(gray)
    if not len(arcs):
        return []
    fields = _features(gray, arcs)
    supported = fields[_credible(fields)]
    results = []
    for row in supported:
        frame = _body(gray, row)
        if frame is None:
            continue
        d, length, slope = frame
        # An adjacent steering assembly occludes the further bike in a row.
        _z, x, y, r = row[:4]
        others = [
            q
            for q in supported
            if d * (q[1] - x) > r and abs(q[2] - y) < r and abs(q[-1] - row[-1]) < 0.2
        ]
        adjacent = [
            q
            for q in supported
            if r < abs(q[1] - x) < 2.8 * r
            and abs(q[2] - y) < r
            and abs(q[-1] - row[-1]) < 0.2
        ]
        if adjacent:
            # Use the other axle as a perspective reference. The next
            # visible tank ends before another assembly in a tight row.
            length = min(length, 2.35)
            slope = min(slope, 0.14)
        if others:
            spacing = min(abs(q[1] - x) / r for q in others)
            length = min(length, spacing * 0.9)
            slope = min(0.25, slope)
        parts = _outline(gray, row, d, length, slope)
        results.append(
            (
                float(row[4]),
                parts,
                "road contact, steering shaft and chassis",
                {"method": "grayscale rules", "span": round(float(length), 2)},
            )
        )
    return results
