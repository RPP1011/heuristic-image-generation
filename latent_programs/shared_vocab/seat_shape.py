"""Find repeated narrow uprights between a rail and a seat or occluder.

The input is a gray image with a 160 pixel long side. Horizontal spacing
provides the scale. All returned contours are in the original pixel space.
"""

import cv2 as cv
import numpy as np


def read(image, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        image,
        x.reshape(len(x), -1).astype("f"),
        y.reshape(len(y), -1).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(x.shape)


def repetitions(dx):
    """Four approximately equally spaced strips, each bounded by opposing edges."""
    strength = abs(dx)
    y, x = np.where(
        (strength == cv.dilate(strength, np.ones((1, 3), "u1"))) & (strength > 3)
    )
    idx = np.flatnonzero(
        (np.diff(y) == 0)
        & (np.diff(x) >= 2)
        & (np.diff(x) < 14)
        & (dx[y[:-1], x[:-1]] * dx[y[1:], x[1:]] < 0)
    )
    center = 0.5 * (x[idx] + x[idx + 1])
    width = x[idx + 1] - x[idx]
    for sign in [1, -1]:
        k = np.flatnonzero(dx[y[idx], x[idx]] * sign > 0)
        if len(k) < 4:
            continue
        positions = center[k]
        levels = y[idx[k]]
        pitch = (positions[3:] - positions[:-3]) / 3
        ok = (levels[:-3] == levels[3:]) & (pitch >= 3.5) & (pitch <= 18)
        step = np.diff(positions)
        for j in range(3):
            ok &= abs(step[j : len(pitch) + j] - pitch) < 0.35 * pitch
        for j in np.flatnonzero(ok):
            w = width[k[j : j + 4]]
            if max(w) > 2 * min(w) or not 0.2 < w.mean() / pitch[j] < 0.75:
                continue
            yield positions[j : j + 4], levels[j], w, sign


def lattice(g):
    """Test whether the same edges continue along one shared direction."""
    dx = cv.Sobel(cv.GaussianBlur(g, (3, 3), 0.55), cv.CV_32F, 1, 0) / 8
    hypotheses = list(repetitions(dx))
    if not hypotheses:
        return
    X, Y, W, P = [np.array(r) for r in zip(*hypotheses, strict=True)]
    pitch = (X[:, -1] - X[:, 0]) / 3
    center = X.mean(1)
    ok = (
        np.max(abs(X - center[:, None] - pitch[:, None] * (np.arange(4) - 1.5)), axis=1)
        < pitch * 0.16
    )
    X, Y, W, P, pitch = (z[ok] for z in (X, Y, W, P, pitch))
    if not len(X):
        return
    slopes = np.arange(-0.3, 0.31, 0.1)
    t = np.linspace(-0.95, 0.95, 11)
    xx = (
        X[:, None, None, :, None]
        + W[:, None, None, :, None] * [0.5, -0.5]
        + pitch[:, None, None, None, None]
        * slopes[None, :, None, None, None]
        * t[None, None, :, None, None]
    )
    yy = Y[:, None] + pitch[:, None] * t[None, :]
    strength = (
        read(dx, xx, yy[:, None, :, None, None])
        * P[:, None, None, None, None]
        * [-1, 1]
    )
    val = (
        strength > np.maximum(2, strength.mean((2, 3, 4), keepdims=True) * 0.3)
    ).mean((2, 3, 4))
    qualities = val.max(1)
    keep = []
    for i in np.argsort(-qualities):
        if qualities[i] < 0.835:
            break
        mid = X[i].mean()
        if any(np.hypot(Y[i] - y, mid - x) < 1.8 * pitch[i] for x, y in keep):
            continue
        keep.append((mid, Y[i]))
        j = val[i].argmax()
        yield qualities[i], X[i], Y[i], P[i], slopes[j], strength[i, j].mean()


def extent(g, X, Y, sign, slope, amp, pitch):
    """Reject repeating backgrounds and strips with strong crosswise texture."""
    step = np.arange(-5, 5.01, 0.25)
    y = Y + step * pitch
    x = np.r_[X[0] + pitch * np.arange(-3, 0), X, X[-1] + pitch * np.arange(1, 4)]
    xx = (
        x[None, :, None]
        + (y[:, None, None] - Y) * slope
        + pitch * np.array([-0.5, 0, 0.5])
    )
    q = read(g, xx, y[:, None, None])
    response = (q[:, :, 1] - 0.5 * (q[:, :, 0] + q[:, :, 2])) * sign
    level = max(5, 0.4 * amp)
    count = (response[:, 3:7] > level).sum(1)
    u = np.max(np.nonzero(count[:20] < 3)[0], initial=-1) + 1
    b = 20 + np.min(np.nonzero(count[20:] < 3)[0], initial=21)
    if not 7 <= b - u <= 26:
        return
    if (count[:u] >= 3).sum() + (count[b:] >= 3).sum() > 1:
        return
    wide = response[u:b].mean(0) > level * 1.5
    if wide[:3].sum() + wide[-3:].sum() > 2:
        return
    core = response[u:b, 3:7]
    if core.std() > 0.72 * core.mean():
        return
    start = round(y[u])
    stop = min(len(g) - 1, round(y[b - 1]))
    tt = np.linspace(start + pitch * 0.24, stop - pitch * 0.24, 10)
    xx = X[:, None] + (tt[None, :] - Y) * slope
    strip = read(g, xx, tt[None, :])
    gap = read(g, xx + 0.5 * pitch, tt[None, :])[:-1]
    contrast = (strip[:-1] - gap) * sign
    if max(strip.std(1).mean(), gap.std(1).mean()) > 0.4 * contrast.mean():
        return
    return start, stop


def rim(g, center, y0, slope, amp, pitch, boundary, side):
    """Find a continuous edge across all posts. The upper rim can curve."""
    tilts = np.arange(-3, 4) * 0.15
    dip = [0, 0.08, 0.16, 0.24] if side < 0 else [0]
    height = np.arange(0, 2.5 if side < 0 else 0.75, 0.125)
    a, b, c = np.array(np.meshgrid(tilts, dip, height)).reshape(3, -1, 1)
    x = np.linspace(-1.8, 1.8, 25)
    y = boundary + pitch * (a * x + b * x * x + side * c)
    xx = center + slope * (y - y0) + pitch * x
    grad = read(g, xx, y - side * pitch * 0.27) - read(g, xx, y + side * pitch * 0.27)
    good = np.sign(grad) * (abs(grad) > max(6, 0.4 * amp))
    metric = abs(good.mean(1)) + 0.17 * np.minimum(1, abs(grad.mean(1)) / (amp * 2))
    j = metric.argmax()
    return metric[j], a[j, 0], b[j, 0], c[j, 0], y[j, len(x) // 2]


def supports(g, x, y, pitch, tilt, pol):
    """Seek paired edges below the seat, independently of the upper slats."""
    a, b = np.meshgrid(np.linspace(-5, 5, 81), np.arange(-0.45, 0.46, 0.075))
    h = np.linspace(0.45, 6.5, 24)
    yy = y + pitch * (a[:, :, None] * tilt + h)
    xx = x + pitch * (a[:, :, None] + h * b[:, :, None])
    mid = read(g, xx, yy)
    contrast = np.minimum(
        pol * (mid - read(g, xx - 0.58 * pitch, yy)),
        pol * (mid - read(g, xx + 0.58 * pitch, yy)),
    )
    ok = (contrast > 10) & (yy < len(g) - 0.5)
    scores = np.cumsum(ok - 0.57, axis=2)
    best = scores.max(2)
    bars = []
    for _ in range(4):
        j, k = np.unravel_index(best.argmax(), best.shape)
        length = h[scores[j, k].argmax()]
        if best[j, k] < 4:
            break
        bars.append((a[j, k], b[j, k], length))
        best[abs(a - a[j, k]) < 1.25] = 0
    return bars


def bar(start, end, half_width):
    corners = np.array([start, end, end, start])
    return corners + half_width * np.array([[-1, 0], [-1, 0], [1, 0], [1, 0]])


def search(gray160):
    """A chair needs a top rail plus leg support or a distinct occlusion boundary."""
    g = gray160.astype("f")
    for quality, X, Y, sign, slope, amp in lattice(gray160):
        pitch = np.ptp(X) / 3
        center = X.mean()
        bounds = extent(g, X, Y, sign, slope, amp, pitch)
        if not bounds:
            continue
        start, stop = bounds
        if start < 0.8 * pitch:
            continue
        strength, tilt, dip, depth, top = rim(
            g, center, Y, slope, amp, pitch, start, -1
        )
        if strength < 0.95 or depth < 0.75:
            continue
        bottom_score, angle, _, _, bottom = rim(
            g, center, Y, slope, amp, pitch, stop, 1
        )
        clipped = stop >= len(g) - 1
        # A straight border above a few cut-off lines also occurs in walls and cloth.
        if clipped and (not dip or stop - start < 2 * pitch):
            continue
        if not clipped and bottom_score < 0.88:
            continue
        # Across a tabletop the periodic pattern terminates on a smooth plane.
        base = center + slope * (bottom - Y)
        legs = [] if clipped else supports(g, base, bottom, pitch, angle, sign)
        supported = len(legs) >= 2 and np.ptp([d[0] for d in legs]) > 2.6
        if not supported:
            if abs(tilt - angle) < 0.12 and dip < 0.08:
                continue
            if not clipped:
                x = np.linspace(-1.6, 1.6, 25)
                y = bottom + pitch * (angle * x + np.linspace(0.22, 0.85, 8)[:, None])
                surface = read(g, base + pitch * x + slope * (y - bottom), y)
                if surface.std() > 0.5 * amp:
                    continue
            if not tilt and not dip:
                continue
        # The cap and vertical slats leave the gaps open in the latent.
        x = np.linspace(-2.45, 2.45, 7)
        y = top + pitch * (tilt * x + dip * x * x)
        low = start + pitch * tilt * x
        y = np.minimum(y, low - 0.25 * pitch)
        cap = np.column_stack((center + x * pitch + slope * (y - Y), y))
        corners = np.column_stack((center + x * pitch + slope * (low - Y), low))
        parts = [("chair", np.vstack((cap, corners[[-1, 0]])))]
        for a in X:
            y1 = start + tilt * (a - center)
            y2 = stop if clipped else bottom + angle * (a - center)
            parts.append(
                (
                    "chair_slat",
                    bar(
                        [a + slope * (y1 - Y), y1],
                        [a + slope * (y2 - Y), y2],
                        pitch * 0.24,
                    ),
                )
            )
        if supported:
            for offset, direction, length in legs:
                x = base + offset * pitch
                y = bottom + angle * offset * pitch
                parts.append(
                    (
                        "chair_leg",
                        bar(
                            [x, y],
                            [x + direction * length * pitch, y + length * pitch],
                            pitch * 0.32,
                        ),
                    )
                )
            ends = np.array(
                [
                    min(-2, min(a[0] for a in legs) - 0.4),
                    max(2, max(a[0] for a in legs) + 0.4),
                ]
            )
            line = np.column_stack((base + pitch * ends, bottom + angle * pitch * ends))
            parts.append(
                (
                    "seat",
                    np.vstack(
                        (line - [0, 0.25 * pitch], line[::-1] + [0, 0.6 * pitch])
                    ),
                )
            )
        yield (
            float(quality),
            [(role, np.clip(q, 0, g.shape[1::-1])) for role, q in parts],
        )


def propose(gray160):
    """Search both directions to handle ties in lattice orientation near frame cuts."""
    options = list(search(gray160))
    width = gray160.shape[1]
    for strength, parts in search(gray160[:, ::-1]):
        options.append(
            (strength, [(name, [width, 0] - q * [1, -1]) for name, q in parts])
        )
    selected = []
    for strength, parts in sorted(options, key=lambda p: -p[0]):
        rail = parts[0][1]
        xy = rail.mean(0)
        if any(
            np.linalg.norm(xy - center) < 0.72 * np.ptp(rail[:, 0])
            for center in selected
        ):
            continue
        yield strength, parts
        selected.append(xy)
