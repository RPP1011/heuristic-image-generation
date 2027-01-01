"""Find paired cabinet fronts from aligned knobs and three surrounding uprights."""

import cv2 as cv
import numpy as np

RULE = "paired knobs interrupt smooth rails either side of a shared upright"


def pairs(g):
    s = cv.GaussianBlur(g.astype("f"), (3, 3), 0.50)
    low = s == cv.erode(s, np.ones((3, 3), "u1"))
    up, down = s[:-6, 2:-2], s[6:, 2:-2]
    left, right = s[3:-3, :-4], s[3:-3, 4:]
    t = s[3:-3, 2:-2]
    y, x = np.where(
        low[3:-3, 2:-2]
        & (np.minimum(up, down) - t > 9)
        & (np.minimum(left, right) - t > 6)
        & (abs(up - down) < 26)
    )
    x = x + 2
    y = y + 3
    if not len(x) or len(x) > 500:
        return
    u, v = np.where(
        (x[None] - x[:, None] >= 3)
        & (x[None] - x[:, None] <= 13)
        & (abs(y[None] - y[:, None]) <= 1)
    )
    if not len(u):
        return
    m = s[y, x]
    base = (s[y + 3, x] + s[y - 3, x]) * 0.5
    diff = base - m
    ratio = np.minimum(diff[u], diff[v]) / np.maximum(diff[u], diff[v])
    valid = (ratio > 0.53) & (abs(m[u] - m[v]) < 32) & (abs(base[u] - base[v]) < 28)
    for i, j in zip(u[valid], v[valid]):
        a, b, c, d = map(int, (x[i], y[i], x[j], y[j]))
        gap = c - a
        if gap < 4 or b != d:
            continue
        Y = (b + d) // 2
        if min(Y, len(g) - 1 - Y) < gap + 2:
            continue
        above = s[Y - gap - 1 : Y - 2, a : c + 1]
        below = s[Y + 3 : Y + gap + 2, a : c + 1]
        noise = (
            abs(np.diff(above, axis=0)).mean() + abs(np.diff(below, axis=0)).mean()
        ) * 0.5
        body = s[Y, a + 1 : c].max() - max(s[b, a], s[d, c])
        if noise > 1.7 or body < 24:
            continue
        yield (a, b, c, d), float(noise), float(body)


def measure(g, pts):
    ax, ay, bx, by = pts
    h, w = g.shape
    x = (ax + bx) / 2
    y = (ay + by) / 2
    d = bx - ax
    # For long vertical frames look for edges either side and in center
    offsets = np.arange(-min(58, int(7 * d), int(y)), min(58, int(7 * d), int(h - y)))
    slopes = np.arange(-0.125, 0.126, 0.025)
    if len(offsets) < 5 * d:
        return
    u = np.arange(w)
    a = (
        cv.remap(
            g,
            (u + offsets[:, None] * slopes[:, None, None]).astype("f").reshape(-1, w),
            np.broadcast_to(
                (y + offsets).astype("f")[None, :, None], (len(slopes), len(offsets), w)
            ).reshape(-1, w),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(slopes), -1, w)
        .astype(float)
    )
    changes = np.minimum(abs(a[:, :, 2:] - a[:, :, :-2]) / 20, 1)
    support = changes.mean(1)
    opt = support.max(0)
    left = np.flatnonzero((x - u[1:-1] > 2 * d) & (x - u[1:-1] < 8 * d))
    right = np.flatnonzero((u[1:-1] - x > 2 * d) & (u[1:-1] - x < 8 * d))
    if min(len(left), len(right)) == 0:
        return
    mid = np.flatnonzero(abs(u[1:-1] - x) < 0.43 * d)
    col = np.array([z[opt[z].argmax()] for z in (left, mid, right)])
    ang = support[:, col].argmax(0)
    sl = slopes[ang]
    m = opt[col]
    outer = col + 1
    ratio = min(x - outer[0], outer[2] - x) / max(x - outer[0], outer[2] - x)
    if min(m) < 0.55 or ratio < 0.45 or abs(sl[1]) > 0.06:
        return
    return outer, sl, m


def endpoints(g, x0, x1, y, m, n, d):
    # Vertical change along an aligned horizontal span of the bay.
    w = x1 - x0
    u = np.linspace(0.08, 0.92, 32)
    dy = np.arange(-int(y), len(g) - int(y))
    slopes = np.arange(-0.20, 0.21, 0.04)
    h = dy[:, None, None] + slopes[None, :, None] * (u - 0.5) * w
    xx = x0 + u * w + h * (m + u * (n - m))
    z = (
        cv.remap(
            g,
            np.stack([xx, y + h], axis=-1).astype("f").reshape(-1, len(u), 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(h.shape)
        .astype("f")
    )
    change = np.minimum(abs(z[3:] - z[:-3]) / 24, 1).mean(2)
    good = abs(dy[1:-2]) >= max(1.5 * d, 0.24 * w)
    score = change * good[:, None] - 0.25 * abs(slopes)[None, :]
    upper = score * ((dy[1:-2] < 0)[:, None])
    lower = score * ((dy[1:-2] > 0)[:, None])

    def pick(q, default):
        i, j = np.unravel_index(q.argmax(), q.shape)
        if q[i, j] < 0.42:
            return default, 0, 0
        return y + dy[i + 1] + 0.5, float(slopes[j]), float(q[i, j])

    return pick(upper, 0), pick(lower, len(g))


def _interrupt(g, pts):
    """A long shadow through the space between handles indicates a crossbar."""
    left, y, right, _ = pts
    cols = [left, right]
    a = g[y - 2 : y + 3].astype(float)
    depth = np.minimum(a[0, cols], a[4, cols]) - a[2, cols]
    center = (left + right) // 2
    gap = a[2, center] - 0.5 * (a[0, center] + a[4, center])
    return min(depth) > 22 and abs(gap) < 15


def _family(gray, pts, rails):
    a, b, c, _ = pts
    outer, sl, _ = rails
    x, _, z = outer
    u, _, w = sl
    gap = c - a
    mid = (a + c) / 2
    top, base = endpoints(gray, x, z, b, u, w, gap)
    t, st, rt = top
    bottom, sb, rb = base
    if max(rt, rb) < 0.56:
        return
    # Cross shelves can form stronger lines than the top of a cropped door.
    if b - t < 0.6 * (z - x) and b < z - x and bottom - b > 0.22 * (z - x):
        t, st = 0, 0
    if bottom - t < 0.65 * (z - x) or bottom - t > 2.25 * (z - x):
        return
    X = np.array([x, mid, z])

    def cross(y, s):
        ys = y + s * (X - (x + z) * 0.5)
        return np.column_stack((X + (ys - b) * sl, ys))

    roof = cross(t, st)
    floor = cross(bottom, sb)
    if np.any(np.diff(roof[:, 0]) < gap) or np.any(np.diff(floor[:, 0]) < gap):
        return
    result = []
    for j, center in enumerate((a, c)):
        q = np.array([roof[j], roof[j + 1], floor[j + 1], floor[j]])
        # Width of the paired dark marks scales with their separation.
        radius = max(1, 0.23 * gap)
        ring = np.arange(8) * np.pi / 4
        knob = [center, b] + radius * np.column_stack([np.cos(ring), np.sin(ring)])
        result.extend([("cabinet_door", q), ("door_knob", knob)])
    return result


def refine(rows, size, gray, rgb, *, trace=False):
    """Install the doors behind earlier objects with separately movable knobs."""
    if (
        len(rows) > 92
        or min(gray.shape) < 15
        or any(a.get("role") == "cabinet_door" for a, _, _ in rows)
    ):
        return rows
    for pts, noise, contrast in pairs(gray):
        if not _interrupt(gray, pts):
            continue
        rails = measure(gray, pts)
        if rails is None:
            continue
        family = _family(gray, pts, rails)
        if not family:
            continue
        start = len(rows)
        out = rows.copy()
        for j, (name, polygon) in enumerate(family):
            part = {"form": "metal" if j % 2 else "wood", "role": name}
            if j % 2:
                part["parent"] = start + j - 1
            detail = (
                {
                    "rule": RULE,
                    "method": "grayscale rules",
                    "inferred_role": name,
                    "uncertain": True,
                    "upright_support": np.round(rails[2], 3).tolist(),
                    "local_noise": round(noise, 3),
                    "gap_contrast": round(contrast, 3),
                }
                if trace
                else RULE
            )
            out.append(
                (part, np.clip((polygon + 0.5) / gray.shape[::-1], 0, 1) * size, detail)
            )
        from .object_shapes import reindex

        return reindex(out, [*range(start, start + 4), *range(start)])
    return rows
