"""Closed two-door refrigerator fronts, reconstructed from the door joint.

A slim horizontal gap must terminate at a pair of long, nearly parallel
edges. Fit both doors in the local coordinate frame of the joint. This
covers top-freezer layouts with an exposed lower panel. Side-by-side
designs, open doors and heavily obstructed panels are out of scope.
"""

import cv2 as cv
import numpy as np


def _seams(g):
    """Find sustained narrow gaps, aligning to the trough between both edges."""
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD, 1).detect(g)[0]
    if lines is None:
        return
    h, _ = g.shape
    lines = lines.reshape(-1, 4)
    a, b, c, d = lines.T
    ok = (abs(c - a) >= 17) & (abs(b - d) < 0.23 * abs(c - a)) & (b > 9) & (b < h - 9)
    if not np.any(ok):
        return
    lines = lines[ok].reshape(-1, 2, 2)
    rev = lines[:, 0, 0] > lines[:, 1, 0]
    lines[rev] = lines[rev, ::-1]
    x, y, r, z = lines.reshape(-1, 4).T
    length = r - x
    t = np.linspace(0.09, 0.91, 24, dtype="f")
    u = np.broadcast_to(
        (x[:, None] + length[:, None] * t)[:, None, :], (len(x), 15, len(t))
    )
    v = (
        y[:, None, None]
        + (z - y)[:, None, None] * t
        + np.arange(-7, 8, dtype="f")[None, :, None]
    )
    p = (
        cv.remap(
            g,
            u.reshape(-1, len(t)),
            v.reshape(-1, len(t)),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(u.shape)
        .astype("f")
    )
    d = np.minimum(p[:, :-8], p[:, 8:]) - p[:, 4:-4]
    support = np.clip(d / 20, -1, 1).mean(2)
    best = support.argmax(1)
    for i, b in enumerate(best):
        if support[i, b] < 0.57:
            continue
        yield (float(x[i]), float(y[i] + b - 3), float(r[i]), float(z[i] + b - 3))


def _sides(g, seam):
    """Measure each side independently, including perspective tilt."""
    x, y, r, z = seam
    length = r - x
    t = np.arange(-min(80, round(length)), min(125, round(length * 1.35)), dtype="f")
    angles = np.arange(-0.18, 0.201, 0.025, dtype="f")
    u = np.arange(-round(0.25 * length), round(0.25 * length) + 1, dtype="f")
    vp = t[None, :, None] + np.asarray([y, z], dtype="f")[:, None, None]
    xp = (
        np.asarray([x, r], dtype="f")[:, None, None, None]
        + angles[None, :, None, None] * t[None, None, :, None]
        + u
    )
    q = (
        cv.remap(
            g,
            xp.reshape(-1, len(u)),
            np.broadcast_to(vp[:, None], xp.shape).reshape(-1, len(u)),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(xp.shape)
        .astype("f")
    )
    d = np.abs(q[:, :, :, 2:] - q[:, :, :, :-2])
    weights = np.exp(-np.abs(angles)[:, None]) * np.maximum(
        0.5, 1 - np.abs(u[1:-1][None, :] / length) * 1.4
    )
    strength = np.minimum(d / 28, 1).mean(2) * weights
    vals = []
    for row, c in zip(strength, [x, r]):
        a, b = np.unravel_index(row.argmax(), row.shape)
        vals.extend([float(c + u[b + 1]), float(angles[a]), float(row[a, b])])
    return vals


def _fit(g, s, v):
    x, y, r, z = s
    left, m, a, right, n, b = v
    width = right - left
    height, cols = g.shape
    if (
        width < 24
        or min(a, b) <= 0.30
        or a + b <= 1.10
        or abs(m - n) >= 0.16
        or min(left, cols - right) < 4
        or y < 0.38 * width
        or height - y < 0.42 * width
    ):
        return

    # Rectify a bank of strips parallel to the measured junction. The
    # separate slopes allow the housing to taper as it recedes.
    off = np.arange(-round(1.2 * width) - 3, round(2.4 * width) + 4, dtype="f")
    u = np.linspace(0, 1, 41, dtype="f")
    xp = left + off[:, None] * m + (width + off[:, None] * (n - m)) * u
    yp = y + (z - y) * (xp - x) / (r - x) + off[:, None]
    field = cv.remap(g, xp, yp, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(
        "f"
    )
    mid = field[:, 5:-5]
    center = round(1.2 * width) + 3
    edges = np.minimum(np.abs(mid[2:] - mid[:-2]) / 25, 1).mean(1)

    def stop(sign, lo, hi, typical):
        # Bias towards common proportions only within supported ranges.
        length = sign * off[1:-1]
        valid = (
            (length > lo * width)
            & (length < hi * width)
            & (y + off[1:-1] > 0)
            & (y + off[1:-1] < height)
        )
        score = edges * valid * (1 - 0.3 * np.abs(length / width - typical))
        k = score.argmax()
        return sign * (k + 1 - center), float(edges[k]) if score[k] > 0 else 0.0

    top, upper_edge = stop(-1, 0.43, 1.16, 0.70)
    bottom, lower_edge = stop(1, 1.04, 2.37, 1.46)
    if (
        min(upper_edge, lower_edge) <= 0.2
        or top <= 0.5 * width
        or bottom <= 1.3 * top
        or top + bottom <= 0.43 * height
        or y + bottom <= 0.54 * height
    ):
        return

    seam = np.minimum(mid[center - 4], mid[center + 4]) - mid[center]
    continuous = (seam > 12).mean()
    strip = mid[center - 5 : center + 6].mean(1)
    thickness = int((strip < mid[center].mean() + 0.45 * seam.mean()).sum())
    if continuous <= 0.54 or not 1 <= thickness <= 4:
        return

    # Allow magnets or notes on one panel. Repeated shelving, screens
    # with text bands and busy backgrounds break the longer door surface.
    def flat(arr):
        dy = np.abs(arr[2:] - arr[:-2])[:, 1:-1]
        dx = np.abs(arr[:, 2:] - arr[:, :-2])[1:-1]
        return float(((dy + dx) < 16).mean())

    upper = mid[center - top + 3 : center - 3]
    lower = mid[center + 3 : center + bottom - 3]
    upper_flat, lower_flat = flat(upper), flat(lower)
    change = abs(upper.mean() - lower.mean())
    body = mid[center + 4 : center + bottom - 3]
    smooth_columns = (np.abs(np.diff(body, axis=1)) < 8).mean(1)
    if (
        upper_flat <= 0.28
        or lower_flat <= 0.73
        or max(upper_flat, lower_flat) <= 0.84
        or upper_flat + lower_flat <= 1.18
        or change >= (38 if upper_flat > 0.9 else 25)
        or (smooth_columns > 0.8).mean() <= 0.83
        or (upper_flat < 0.9 and np.abs(np.diff(body, axis=0)).mean() > 5)
    ):
        return

    def line(delta):
        xx = np.array([left + delta * m, right + delta * n])
        yy = y + (z - y) * (xx - x) / (r - x) + delta
        return np.clip(np.column_stack((xx, yy)) + 0.5, 0, (cols, height))

    def span(start, end):
        return np.vstack((start, end[::-1]))

    roof = line(-top)
    base = line(bottom)
    above = line(-thickness / 2)
    below = line(thickness / 2)
    quality = (
        a + b + upper_edge + lower_edge + continuous + upper_flat + lower_flat
    ) / 7
    return float(quality), [
        ("refrigerator", span(roof, base)),
        ("upper_door", span(roof, above)),
        ("lower_door", span(below, base)),
        ("door_divider", span(above, below)),
    ]


def _paired(g, family):
    """Join a second column only if all three cross rails extend to its side.

    Some appliances share a continuous full-width cap and plinth with an
    adjoining unit. Keep both lower panels editable, and leave the purpose
    of the neighbouring upper compartment undecided.
    """
    _, front = family[0]
    _, door = family[2]
    roof = front[:2]
    joint = door[:2]
    base = front[[3, 2]]
    grid = np.linspace(0.1, 0.9, 32)
    for side in (0, 1):
        steps = np.arange(0.85, 1.16, 0.02)

        # Search one module out from the inner stile for a full-height edge.
        def extend(line, scale, side=side):
            return (
                line[side]
                + (line[side] - line[1 - side]) * np.asarray(scale)[..., None]
            )

        lo = extend(roof, steps)
        hi = extend(base, steps)
        edges = (
            lo[:, None]
            + (hi - lo)[:, None] * np.linspace(0.03, 0.97, 80)[None, :, None]
        )

        def sample(points):
            return cv.remap(
                g,
                (points - 0.5).astype("f"),
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            ).astype("f")

        support = (abs(sample(edges + [1.5, 0]) - sample(edges - [1.5, 0])) > 22).mean(
            1
        )
        if max(support) < 0.85:
            continue
        scale = steps[support.argmax()]
        # The far side must terminate the same top, middle and bottom rails.
        cross = np.stack(
            [
                extend(line, np.linspace(0.12 * scale, 0.90 * scale, 36))
                for line in (roof, joint, base)
            ]
        )
        strip = np.stack([sample(cross + [0, delta]) for delta in range(-3, 4)])
        if min((np.ptp(strip, axis=0) > 22).mean(1)) < 0.75:
            continue
        a = extend(roof, scale)
        b = extend(joint, scale)
        c = extend(base, scale)
        outer = np.array([a, b, c])
        if (outer < 0).any() or (outer > g.shape[::-1]).any():
            continue
        # Verify the material continues across the two lower panels.

        def panel(start, end, side=side):
            p = start + (end - start) * grid[:, None]
            mid = joint[side] + (base[side] - joint[side]) * grid[:, None]
            return sample(mid[:, None] + (p - mid)[:, None] * grid[None, :, None])

        adjacent = panel(b, c)
        main = panel(joint[1 - side], base[1 - side])
        if abs(adjacent.mean() - main.mean()) > 30 or adjacent.std() > 18:
            continue
        # A plain repeat of the same door pair could be a second
        # independent cabinet. Require a distinct inset above the
        # matching panel before treating this as a shared enclosure.
        near = roof[side] + (joint[side] - roof[side]) * grid[:, None]
        far = a + (b - a) * grid[:, None]
        inset = sample(near[:, None] + (far - near)[:, None] * grid[None, :, None])
        profile = inset.mean(1)
        if np.ptp(profile) < 45 or abs(profile.mean() - adjacent.mean()) < 35:
            continue
        housing = front.copy()
        housing[side], housing[3 - side] = a, c
        part = np.array([joint[side], b, c, base[side]])
        if side == 0:
            part = part[[1, 0, 3, 2]]
        return [(family[0][0], housing), *family[1:], ("adjacent_panel", part)]
    return family


def propose(gray):
    """Yield (score, [(role, polygon), ...]) for each distinct housing.

    Input is unpadded grayscale at 160 px on its longer side. Coordinates
    are in that frame. Each door and separator is a child of the first
    polygon, the front of the refrigerator.
    """
    if min(gray.shape) < 32:
        return
    choices = []
    h, _ = gray.shape
    for s in _seams(gray):
        x, y, r, z = s
        length = r - x
        if length > 0.64 * h or (y + z) >= h or y < 0.1 * h:
            continue
        fit = _fit(gray, s, _sides(gray, s))
        if fit:
            choices.append(fit)
    seen = []
    for score, family in sorted(choices, key=lambda c: -c[0]):
        divider = family[-1][1]
        center = divider.mean(0)
        if any(np.linalg.norm(center - c) < 0.85 * np.ptp(divider[:, 0]) for c in seen):
            continue
        seen.append(center)
        yield score, _paired(gray, family)
