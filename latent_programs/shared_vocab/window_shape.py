"""Find front-facing framed windows with one or more supported mullions.

The rule favors panes lighter than the shared frame. Competing quadrilaterals
come from paired line segments and locally closed outlines. All geometry stays
in the unpadded 160-pixel frame. No scene label, filename or prior is used.
"""

import cv2 as cv
import numpy as np

from .seat_shape import read


def bands(line, horizontal=True):
    """Bridge short gaps between collinear fragments of a frame edge."""
    x, y, r, b = line.T if horizontal else line[:, [1, 0, 3, 2]].T
    ok = (abs(r - x) >= 11) & (abs(b - y) < 0.32 * abs(r - x))
    if not ok.any():
        return np.empty((0, 6))
    x, y, r, b = [v[ok] for v in (x, y, r, b)]
    slope = (b - y) / (r - x)
    c = y - slope * x
    left = np.minimum(x, r)
    right = np.maximum(x, r)
    err = (slope[:, None] - slope) * (0.5 * (x + r)) + c[:, None] - c
    near = (
        (abs(err) < 1.45)
        & (abs(slope[:, None] - slope) < 0.09)
        & (right - left[:, None] > -8)
        & (left - right[:, None] < 8)
    )
    left = np.min(np.where(near, left, 1e5), axis=1)
    right = np.max(np.where(near, right, -1e5), axis=1)
    return np.stack([left, right, slope, c, left * slope + c, right * slope + c], 1)


def grid(g):
    """Intersect matched rails with the best adjacent upright on each side."""
    d = cv.createLineSegmentDetector(1).detect(g)[0]
    if d is None:
        return []
    d = d.reshape(-1, 4)
    H, V = bands(d), bands(d, False)
    H = H[H[:, 1] - H[:, 0] > 21]
    V = V[V[:, 1] - V[:, 0] > 15]
    if len(H) < 2 or len(V) < 2:
        return []
    x, r, m, c, y, b = H.T
    w = r - x
    dx = x - x[:, None]
    dr = r - r[:, None]
    h = (y + b) * 0.5 - ((y + b) * 0.5)[:, None]
    wid = 0.5 * (w + w[:, None])
    ok = (
        (h >= 18)
        & (h > 0.32 * wid)
        & (h < 2.5 * wid)
        & (abs(m - m[:, None]) < 0.24)
        & (abs(dx) < 0.34 * wid)
        & (abs(dr) < 0.34 * wid)
    )
    top, bot = np.where(ok)
    if not len(top):
        return []
    height = h[top, bot]
    width = wid[top, bot]
    lo, hi, a, v, _, _ = V.T
    slots = []
    for xx, yy in [(x, y), (r, b)]:
        u, p = xx[top, None], xx[bot, None]
        s, t = yy[top, None], yy[bot, None]
        near = np.maximum(0, np.minimum(hi, t) - np.maximum(lo, s))
        du = abs(a * s + v - u)
        dp = abs(a * t + v - p)
        err = (du + dp) * 0.5
        maxerr = np.maximum(du, dp)
        match = (maxerr < np.maximum(8, 0.28 * width[:, None])) & (
            near > 0.28 * height[:, None]
        )
        val = np.where(match, near / height[:, None] - err / width[:, None], -1)
        k = val.argmax(1)
        valid = val.max(1)
        pts = []
        for z in (top, bot):
            tx = (a[k] * c[z] + v[k]) / (1 - a[k] * m[z])
            ty = m[z] * tx + c[z]
            pts.append(np.stack([tx, ty], 1))
        slots.append((valid, *pts))
    left, tl, bl = slots[0]
    right, tr, br = slots[1]
    q = np.stack([tl, tr, br, bl], 1)
    good = (
        (np.minimum(left, right) > 0.16)
        & (left + right > 0.82)
        & (tl[:, 0] + 16 < tr[:, 0])
        & (bl[:, 0] + 16 < br[:, 0])
        & (q.min((1, 2)) >= -5)
        & ((q - g.shape[::-1]).max((1, 2)) < 5)
    )
    q = q[good]
    if not len(q):
        return []
    idx = np.unique((q.reshape(len(q), 8) / 2).round(), axis=0, return_index=True)[1]
    return q[idx].clip([0, 0], g.shape[::-1])


def outlines(g):
    """Recover closed quadrilaterals even when a thin divider breaks the contour."""
    h, w = g.shape
    s = cv.GaussianBlur(g, (3, 3), 0.75)
    quads = []
    for size in (1, 5):
        filled = (
            cv.morphologyEx(s, cv.MORPH_CLOSE, np.ones((size, size), "u1"))
            if size > 1
            else s
        )
        for level in range(14, 247, 20):
            _, bw = cv.threshold(filled, level, 255, cv.THRESH_BINARY)
            for c in cv.findContours(bw, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
                _x, _y, a, b = cv.boundingRect(c)
                if (
                    min(a, b) < 19
                    or max(a, b) > 3 * min(a, b)
                    or a * b < 680
                    or a * b > h * w * 0.82
                ):
                    continue
                area = cv.contourArea(c)
                if area < 0.68 * a * b:
                    continue
                corners = cv.approxPolyDP(c, 0.045 * cv.arcLength(c, True), True)
                if len(corners) != 4 or not cv.isContourConvex(corners):
                    continue
                q = corners[:, 0]
                center = q.mean(0)
                k = ((q[:, 0] > center[0]) ^ (q[:, 1] > center[1])) + 2 * (
                    q[:, 1] > center[1]
                )
                if len(set(k)) < 4:
                    continue
                q = q[np.argsort(k)]
                side = np.roll(q, -1, axis=0) - q
                if np.any(abs(side[::2, 1]) > 0.32 * abs(side[::2, 0])) or np.any(
                    abs(side[1::2, 0]) > 0.23 * abs(side[1::2, 1])
                ):
                    continue
                quality = cv.contourArea(q) / area
                if not 0.85 < quality < 1.12:
                    continue
                quads.append(q)
    if not quads:
        return []
    v = np.array(quads)
    _, index = np.unique((v.reshape(len(v), 8) / 2).round(), axis=0, return_index=True)
    return v[index].astype("f")


def sample(g, quads):
    """Rectify to 64 intervals per edge with eight extra samples beyond each rim."""
    q = np.array(quads)
    z = np.arange(-8, 73) / 64
    t, s = z[None, None, :], z[None, :, None]
    corners = q[:, :, None, None, :]
    xy = (1 - s[..., None]) * (
        (1 - t[..., None]) * corners[:, 0] + t[..., None] * corners[:, 1]
    ) + s[..., None] * (
        (1 - t[..., None]) * corners[:, 3] + t[..., None] * corners[:, 2]
    )
    return read(g.astype("f"), xy[..., 0], xy[..., 1])


def mullion(a):
    # Continuity of each divider with gaps on both sides. Thin central ridge.
    inner = a[12:69, 12:69]
    scale = max(10, inner.std())
    mid = np.median(inner)
    edges = []
    for side in (a, a[:, ::-1], a.T, a.T[:, ::-1]):
        edge = side[12:69, :13]
        near = side[12:69, 13:18].mean(1)
        outer = (
            ((edge < mid - 0.5 * scale) & (edge < near[:, None] - 0.3 * scale))
            .mean(0)
            .max()
        )
        far = (side[12:69, :8].mean(1) < mid - 0.45 * scale).mean()
        edges.append((outer, far))
    edges = np.array(edges)
    if edges[:, 0].mean() < 0.72 or edges[:, 1].mean() < 0.58:
        return
    choices = []
    for axis, r in enumerate([a, a.T]):
        x = np.arange(24, 57)
        center = r[12:69, x]
        for radius in (3, 5, 7):
            hits = np.minimum(r[12:69, x - radius], r[12:69, x + radius]) - center
            clear = (hits > 0.3 * scale) & (center < mid - 0.5 * scale)
            fraction = clear.mean(0)
            k = fraction.argmax()
            pos = x[k]
            if fraction[k] < 0.72:
                continue
            flanks = [r[12:69, 12 : pos - 3], r[12:69, pos + 4 : 69]]
            stability = min(z.std() / scale for z in flanks)
            choices.append((fraction[k], axis, pos, stability))
    if not choices:
        return
    return max(choices), edges


def details(a, axis, x):
    r = a.T if axis else a
    field = r[11:70]
    iv = field[:, x]
    # Measure how far the dark divider extends on each side of the peak.
    u = field[:, x - 8 : x + 9]
    amp = np.median(np.minimum(u[:, 0], u[:, -1]) - iv)
    v = u < (iv + max(8, amp * 0.6))[:, None]
    left = np.argmax(~v[:, 8::-1], axis=1)
    right = np.argmax(~v[:, 8:], axis=1)
    thick = np.maximum(0, left + right - 1)

    return (
        np.median(thick),
        np.median(abs(thick - np.median(thick))),
        np.std(iv) / max(1, amp),
    )


def splits(a, axis):
    r = a.T if axis else a
    field = r[12:69]
    scale = max(np.std(r[12:69, 12:69]), 12)
    low = np.median(r[12:69, 12:69]) - 0.4 * scale
    x = np.arange(17, 64)
    iv = field[:, x]
    scores = []
    for radius in [3, 5, 7]:
        hits = (
            np.minimum(field[:, x - radius], field[:, x + radius]) - iv > 0.28 * scale
        ) & (iv < low)
        scores.append(hits.mean(0))
    s = np.max(scores, axis=0)
    peaks = []
    for k in s.argsort()[::-1]:
        if s[k] < 0.58:
            break
        if all(abs(x[k] - v) >= 8 for v in peaks):
            peaks.append(x[k])
    return sorted(peaks)


def verify_frame(g, q, a):
    """Reject poorly framed openings, uneven ridges and asymmetric single cuts."""
    if cv.contourArea(q.astype("f")) < 1050 or np.ptp(q[:, 0]) > 0.86 * g.shape[1]:
        return
    if np.min(q[2:, 1]) >= g.shape[0] - 2:
        return
    ans = mullion(a)
    if ans is None:
        return
    (frac, axis, x, lo), edges = ans
    # Only an aperture cut off by the top of the photograph may lack its lintel.
    if np.min(q[:2, 1]) > 1 and edges[2, 0] < 0.72:
        return
    if min(edges[[0, 1, 3], 0]) < 0.55 or (edges[:, 0] < 0.72).sum() > 1:
        return
    r = a.T if axis else a
    field = r[12:69, 12:69]
    scale = max(12, field.std())
    med = np.median(field)
    dark = (med - np.median(r[12:69, x])) / scale
    outside = np.r_[
        r[:8].ravel(), r[-8:].ravel(), r[8:-8, :8].ravel(), r[8:-8, -8:].ravel()
    ]
    margin = (med - np.median(outside)) / scale
    mismatch = (
        np.mean(abs(r[12:69, x - 8 : x - 4].mean(1) - r[12:69, x + 5 : x + 9].mean(1)))
        / scale
    )
    sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    ratio = sides[axis::2].mean() / sides[1 - axis :: 2].mean()
    if min(sides) < 14 or not 0.85 < ratio < 3.3:
        return
    if frac < 0.84 or dark < 1.2 or margin < 1.15 or mismatch > 1 or lo < 0.5:
        return
    thickness, variation, noise = details(a, axis, x)
    s = 0.45 * frac + 0.55 * edges.mean()
    if thickness > 5 or variation > 1 or noise > 0.75:
        return
    primary = splits(a, axis)
    if abs(x - 40) > 7 and not any(abs(x + y - 80) <= 6 for y in primary):
        return
    if abs(x - 40) > 7 and len(primary) < 2:
        return
    if len(primary) < 2 and noise > 0.46 and not splits(a, 1 - axis):
        return
    if np.std(a[12:69, 12:69]) < 16 and len(primary) < 2:
        return
    return s, axis, x


def interpolate(q, u, v):
    return (1 - v) * ((1 - u) * q[0] + u * q[1]) + v * ((1 - u) * q[3] + u * q[2])


def parts(q, a, axis, x):
    divisions = []
    for k in range(2):
        centers = splits(a, k)
        # Keep intact shared boundaries. Ignore thin strips at the casing.
        keep = [z for z in centers if 18 <= z <= 62 and details(a, k, z)[0] <= 6]
        # An off-center peak can lie beside the primary divider.
        if k == axis and not any(abs(x - v) < 4 for v in keep):
            keep = [z for z in keep if abs(x - z) >= 8] + [x]
        positions = [(z - 8) / 64 for z in sorted(keep)]
        divisions.append([0] + positions + [1])
    out = [("window", q)]
    for x1, x2 in zip(divisions[0], divisions[0][1:]):
        for y1, y2 in zip(divisions[1], divisions[1][1:]):
            dx = min(0.032, 0.15 * (x2 - x1))
            dy = min(0.032, 0.15 * (y2 - y1))
            pane = np.array(
                [
                    interpolate(q, u, v)
                    for u, v in [
                        (x1 + dx, y1 + dy),
                        (x2 - dx, y1 + dy),
                        (x2 - dx, y2 - dy),
                        (x1 + dx, y2 - dy),
                    ]
                ]
            )
            out.append(("window_pane", pane))
    return out


def propose_from(g, qs):
    picks = []
    # Bound memory when the image contains a dense grid of repeated frames.
    for start in range(0, len(qs), 64):
        batch = qs[start : start + 64]
        for q, a in zip(batch, sample(g, batch)):
            result = verify_frame(g, q, a)
            if result:
                confidence, axis, x = result
                picks.append((confidence, q, a.copy(), axis, x))
    seen = []
    for confidence, q, a, axis, x in sorted(
        picks, key=lambda r: -r[0] * cv.contourArea(r[1].astype("f")) ** 0.17
    ):
        size = cv.contourArea(q.astype("f"))
        if any(
            cv.intersectConvexConvex(q.astype("f"), p)[0] > 0.28 * min(area, size)
            for area, p in seen
        ):
            continue
        seen.append((size, q.astype("f")))
        yield float(confidence), parts(q, a, axis, x)


def propose(gray):
    """Yield an enclosing frame and the individual glass panes, in native pixels."""
    if min(gray.shape) < 18:
        return
    qs = grid(gray)
    ext = outlines(gray)
    if len(ext):
        qs = np.vstack([ext, qs]) if len(qs) else ext
    if len(qs):
        yield from propose_from(gray, qs)
