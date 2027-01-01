"""Detect repeated mugs with open handles, and clear tumblers with a visible fill line."""

import cv2 as cv
import numpy as np

RULE = "curved handles aligned above common shelf"


def holes(g):
    """Hypothesize a handle aperture from the elongation of a local minimum."""
    width = 11
    signal = cv.subtract(cv.blur(g, (width, width)), g)
    _, label, stats, centers = cv.connectedComponentsWithStats(
        (signal > 15).astype("u1")
    )
    _x, _y, w, h, n = stats.T
    keep = (
        (n >= 16)
        & (n < 550)
        & (np.maximum(w, h) >= 8)
        & (np.maximum(w, h) < 46)
        & (n >= 0.17 * w * h)
    )
    if keep.sum() < 3:
        return np.empty((0, 6))
    iy, ix = np.where(keep[label])
    k = label[iy, ix]
    ix = ix - centers[k, 0]
    iy = iy - centers[k, 1]

    def avg(a):
        return np.bincount(k, a, minlength=len(keep))[keep] / n[keep]

    xx = avg(ix**2)
    yy = avg(iy**2)
    xy = avg(ix * iy)
    diff = np.hypot(xx - yy, 2 * xy)
    major = np.sqrt(8 * (xx + yy + diff))
    minor = np.sqrt(np.maximum(0, 8 * (xx + yy - diff)))
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    ratio = minor / major
    fill = n[keep] / (major * minor + 1e-3)
    good = (
        (ratio > 0.15)
        & (ratio < 0.68)
        & (major >= 8)
        & (fill > 0.58)
        & (abs(angle) > 0.5)
    )
    return np.column_stack((centers[keep], major, minor, angle, fill))[good]


def pairs(holes):
    if len(holes) < 3 or len(holes) > 420:
        return
    x, y, d, _w, t, _f = holes.T
    xx = x[:, None] - x
    yy = y[:, None] - y
    dist = np.hypot(xx, yy)
    a = np.arctan2(yy, xx)
    ok = (
        (xx > 0)
        & (dist > 0.9 * d)
        & (dist < 2.6 * d)
        & (abs(d[:, None] - d) < 0.4 * d)
        & (abs(a) < 1.15)
        & (abs(np.cos(a - t)) < 0.43)
        & (abs(np.cos(a - t[:, None])) < 0.43)
    )
    for j, i in np.argwhere(ok):
        ux = np.array([np.cos(a[j, i]), np.sin(a[j, i])])
        uy = np.array([-ux[1], ux[0]])
        center = holes[i, :2]
        u = (holes[:, :2] - center) @ ux
        v = (holes[:, :2] - center) @ uy
        span = dist[j, i]
        compatible = (
            (abs(v) < 0.29 * d[i])
            & (abs(d - d[i]) < 0.41 * d[i])
            & (np.abs(np.cos(a[j, i] - t)) < 0.52)
        )
        for k in np.flatnonzero(compatible & (abs(u - 2 * span) < 0.38 * span)):
            tangent = holes[k, :2] - center
            step = np.linalg.norm(tangent) * 0.5
            ux = tangent / (step * 2)
            yield i, j, k, ux, step


def read(g, points):
    return cv.remap(
        g, points.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype(float)


def arch(g, pts, ux, uy, scale):
    """A loop begins and ends at the same wall and curves around a dark gap."""
    t = np.linspace(-1.67, 1.67, 19)
    u = np.cos(t) * 0.42
    v = np.sin(t) * 0.53
    ring = scale * np.stack([u, v], axis=-1) @ np.array([ux, uy])
    origins = pts - 0.19 * scale * ux
    pos = origins[:, None, None, :] + np.linspace(0.35, 1.58, 21)[:, None, None] * ring
    val = read(g, pos.reshape(len(pts), -1, 2)).reshape(len(pts), 21, -1)
    peak = val[:, 7:15].max(1)
    core = val[:, :4].mean(1)
    outer = val[:, 17:].mean(1)
    above = np.minimum(peak - core, peak - outer)
    return np.mean(np.clip(above, -25, 45), 1), np.mean(above > 12, 1)


def mounts(g, hh):
    for i, j, k, ux, pitch in pairs(hh):
        ids = np.array([i, j, k])
        pt = hh[ids, :2]
        uy = np.array([-ux[1], ux[0]])
        h = np.median(hh[ids, 2])
        contrast, support = arch(g, pt, ux, uy, h)
        if contrast.mean() < 19 or np.min(support) < 0.42:
            continue
        # Grilles and fencing have a similar return on both sides. The
        # observed loop must be unilateral, with a body on its other side.
        _, opposite = arch(g, pt, -ux, uy, h)
        if support.mean() - opposite.mean() < 0.15:
            continue
        # The supporting surface must extend beyond individual apertures.
        v = np.arange(0.40, 1.57, 0.04)
        x = np.linspace(-1.75, 1.75, 85)
        p = pt.mean(0) + v[:, None, None] * h * uy + x[:, None] * pitch * ux
        slab = read(g, p)
        edge = slab[4:] - slab[:-4]
        heights = v[2:-2]
        strength = np.clip(edge, -40, 40).mean(1)
        loc = strength.argmax()
        offset = heights[loc]
        if strength[loc] < 22 or not 0.62 < offset < 1.12:
            continue
        yield float(strength[loc] + contrast.mean()), pt, ux, uy, h, pitch, offset


def repeated(g):
    found = []
    seen = []
    for score, pt, ux, uy, h, pitch, offset in sorted(
        mounts(g, holes(g)), key=lambda r: -r[0]
    ):
        for center in pt:
            if any(np.linalg.norm(center - c) < 0.55 * pitch for c in seen):
                continue
            seen.append(center)
            # The distance between openings estimates the occupied bay width.
            origin = center - 0.17 * h * ux
            span = min(1.48 * h, 0.94 * pitch)

            def norm(points, origin=origin, ux=ux, uy=uy):
                return np.clip(
                    (origin + 0.5 + np.asarray(points) @ np.array([ux, uy]))
                    / g.shape[::-1],
                    0,
                    1,
                )

            top = -0.81 * h
            base = offset * h
            body = norm(
                [
                    [-span, top],
                    [0, top],
                    [0, base - 0.08 * h],
                    [-0.12 * span, base],
                    [-0.88 * span, base],
                    [-span, base - 0.08 * h],
                ]
            )
            theta = np.linspace(-1.65, 1.65, 6)
            arc = np.stack([np.cos(theta) * 0.42, np.sin(theta) * 0.53], 1) * h
            loop = norm(np.vstack([arc * 1.17, arc[::-1] * 0.83]))
            found.append(
                (
                    score,
                    [("cup", body), ("cup_handle", loop)],
                    RULE,
                    {"pitch": float(pitch)},
                )
            )
    return found


GLASS = "liquid boundary between paired clear walls above a curved foot"


def fills(g):
    """Enclosed lower silhouettes, independent of the upper glass."""
    h, w = g.shape
    for level in range(58, 211, 18):
        binary = cv.threshold(g, level, 255, cv.THRESH_BINARY)[1]
        for c in cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            if len(c) < 6:
                continue
            area = cv.contourArea(c, oriented=True)
            if area < 80:
                continue
            x, y, a, b = cv.boundingRect(c)
            if (
                min(x, w - x - a, h - y - b) < 2
                or y < 0.35 * a
                or a < 15
                or not 0.68 * a < b < 2 * a
                or a > 0.63 * w
            ):
                continue
            if (
                not 0.57 < area / (a * b) < 0.98
                or area < cv.contourArea(cv.convexHull(c)) * 0.89
            ):
                continue
            yield [x, y, a, b, level]


def glasses(g):
    for x, y, w, h, level in fills(g):
        # A fill front bounded by clear walls gives a bright patch above the
        # liquid and opposing narrow troughs that continue the sides.
        def sample(u, v, x=x, y=y, w=w, h=h):
            a, b = np.broadcast_arrays(x + (w - 1) * u, y + (h - 1) * v)
            return cv.remap(
                g,
                a.astype("f"),
                b.astype("f"),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            ).astype(float)

        u, v = np.meshgrid(np.linspace(0.19, 0.81, 14), np.linspace(0.19, 0.76, 14))
        inside = sample(u, v)
        # A single liquid region should stay coherent across the vessel.
        # Side by side materials can otherwise mimic a dark fill boundary.
        if np.ptp(inside.mean(0)) > 28:
            continue
        if np.mean(abs(np.diff(inside, axis=1))) > 6:
            continue
        u, v = np.meshgrid(np.linspace(0.09, 0.91, 14), np.linspace(-0.18, -0.025, 8))
        if np.percentile(sample(u, v), 20) - inside.mean() < 30:
            continue
        u, v = np.meshgrid(np.linspace(-0.13, 0.17, 17), np.linspace(0.31, 0.77, 13))
        walls = []
        for k in (u, 1 - u):
            m = sample(k, v)
            d = m[:, :5].mean(1) - m[:, -5:].mean(1)
            walls.append(np.percentile(d, 24))
        if min(walls) < max(25, 0.75 * max(walls)):
            continue
        u = np.linspace(0.13, 0.87, 14)
        arc = 1 - 0.55 * (u - 0.5) ** 2
        lower = sample(u, arc + 0.085) - sample(u, arc - 0.12)
        if lower.mean() < 50:
            continue
        u, v = np.meshgrid(np.linspace(-0.2, 1.2, 43), np.linspace(-0.33, 1.3, 50))
        patch = sample(u, v)
        edge = []
        for field in (patch[:9, :12], patch[:9, -12:]):
            ridge = np.minimum(field[:, :-6], field[:, 6:]) - field[:, 3:-3]
            edge.append(ridge.mean(0).max())
        if min(edge) < 5:
            continue
        # The middle of the base projects below both edges. A straight
        # rectangle or a split shadow cannot supply the same return.
        base = patch[27:40]
        mask = base < level
        depth = np.where(mask, np.arange(len(base))[:, None], -1).max(0)
        bow = depth[17:26].mean() - 0.5 * (depth[8:12].mean() + depth[-12:-8].mean())
        if bow < 2.5:
            continue
        top = y - 0.33 * (h - 1)
        # The clear wall above the fill is independently visible.
        body = np.array(
            [
                [x, top + 0.09 * w],
                [x + 0.18 * w, top],
                [x + 0.82 * w, top],
                [x + w, top + 0.09 * w],
                [x + w, y + 0.55 * h],
                [x + 0.92 * w, y + 0.84 * h],
                [x + 0.74 * w, y + h],
                [x + 0.26 * w, y + h],
                [x + 0.08 * w, y + 0.84 * h],
                [x, y + 0.55 * h],
            ]
        )
        parts = [("cup", np.clip(body / g.shape[::-1], 0, 1))]
        yield (
            float(min(walls) + lower.mean()),
            parts,
            GLASS,
            {"bow_fraction": round(float(bow / 30), 3)},
        )


def detect(gray, image=None):
    if min(gray.shape) < 24:
        return []
    g = cv.cvtColor(image, cv.COLOR_RGB2GRAY) if image is not None else gray
    out = repeated(g)
    if max(gray.shape) > 160:
        scale = 160 / max(gray.shape)
        gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    seen = []
    for row in sorted(glasses(gray), key=lambda a: -a[0]):
        q = row[1][0][1]
        if any(
            np.linalg.norm(q.mean(0) - p.mean(0)) < 0.5 * np.ptp(q[:, 0]) for p in seen
        ):
            continue
        seen.append(q)
        out.append(row)
    return out
