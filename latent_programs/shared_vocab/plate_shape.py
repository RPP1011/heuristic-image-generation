"""Ellipse hypotheses with measurable rims."""

import cv2
import numpy as np

RULE = "separated place settings or a continuous shallow dish rim"


def ellipses(gray):
    # A closed circular/semi-circular outline with enough measured arc.
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.6)
    edges = cv2.Canny(smooth, 22, 64)
    blobs = [edges, cv2.dilate(edges, np.ones((3, 3), np.uint8))] + [
        cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)[1] for t in (100, 145, 185, 211)
    ]
    candidates = []
    for k, mask in enumerate(blobs):
        for q in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(q) < 26:
                continue
            x, y, w, h = cv2.boundingRect(q)
            if w < 11 or h < 7 or h > 1.28 * w or h < 0.31 * w:
                continue
            if len(q) > 6 * (w + h):
                continue
            if k and abs(cv2.contourArea(q)) < 0.52 * w * h:
                continue
            hull = cv2.convexHull(q)
            if len(hull) < 7:
                continue
            (x, y), (d, e), angle = cv2.fitEllipse(hull)
            if d < 7 or e < 11 or e > gray.shape[1] * 1.22 or d / e < 0.37:
                continue
            if d / e < 0.78 and abs(angle - 90) > 44:
                continue
            if d / e >= 0.81 and abs(angle - 90) > 55 and d / e < 0.90:
                continue
            if abs(cv2.contourArea(hull) / (d * e) - 0.785) > 0.13:
                continue
            candidates.append([x, y, e / 2, d / 2, (angle - 90) * np.pi / 180])
    return np.array(candidates)


angles = np.arange(48) * np.pi / 24
ca = np.cos(angles)
sa = np.sin(angles)


def details(gray):
    c = ellipses(gray)
    # Bound remap indices even for pathological high-frequency inputs.
    c = c[:2500]
    if not len(c):
        return []
    x, y, a, b, t = c.T
    rs = np.array([0.10, 0.25, 0.4, 0.55, 0.7, 0.8, 0.87, 0.935, 1.06, 1.16, 1.32])[
        :, None, None
    ]
    ct = np.cos(t)[:, None]
    st = np.sin(t)[:, None]
    hx = a[:, None] * ca
    hy = b[:, None] * sa
    dx = ct * hx - st * hy
    dy = st * hx + ct * hy
    xx = x[:, None] + rs * dx
    yy = y[:, None] + rs * dy
    v = (
        cv2.remap(
            gray,
            xx.reshape(-1, 48).astype("f"),
            yy.reshape(-1, 48).astype("f"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(xx.shape)
        .astype(float)
    )
    rim = v[7]
    edge = v[7] - v[8]
    outside = v[9]
    inner = v[1:5]
    metrics = np.stack(
        [
            np.mean(edge > 14, 1),
            np.median(edge, 1),
            np.mean(rim > 140, 1),
            np.median(rim, 1),
            np.std(rim, 1),
            np.mean(rim - inner.mean(0) > 24, 1),
            np.std(inner, axis=(0, 2)),
            np.mean(abs(np.diff(inner, axis=2)), (0, 2)),
            np.mean(abs(np.diff(v[10], axis=1)), 1),
            np.mean(np.minimum(v[6], rim) - np.maximum(outside, inner.mean(0)) > 14, 1),
        ],
        1,
    )
    return list(
        zip(c, metrics, dx + x[:, None] + 0.5, dy + y[:, None] + 0.5, strict=True)
    )


def detect(gray):
    """Fit 12 points around each supported dish at search resolution."""
    food = []
    bare = []
    for p, metrics, x, y in details(gray):
        edge, mag, bright, lum, sigma, rich, texture, fine, _around, both = metrics
        if edge < 0.45 or bright < 0.45 or lum < 133 or mag < 9:
            continue
        if p[3] / p[2] < 0.46:
            continue
        poly = list(
            zip(
                np.clip(x[::4], 0, gray.shape[1]),
                np.clip(y[::4], 0, gray.shape[0]),
                strict=True,
            )
        )
        if edge > 0.69 and lum > 170 and sigma < 42 and texture < 15 and fine < 3:
            bare.append((edge + mag / 180 - sigma / 180, p, poly))
        if sigma > 61 or rich < 0.46 or texture < 23 or fine < 6 or both < 0.24:
            continue
        if p[2] < 18 or p[3] < 11:
            continue
        score = edge + bright + rich + both + mag / 150 - sigma / 90
        food.append((score, p, poly))
    empty = []
    for s, p, poly in sorted(bare, reverse=True, key=lambda r: r[0]):
        if not any(
            np.linalg.norm(p[:2] - q[:2]) < max(p[2], q[2]) for _, q, _ in empty
        ):
            empty.append((s, p, poly))
    out = []
    if len(empty) >= 3:
        # Well separated place settings should surround a textured table,
        # not form tightly packed circles on one small surface.
        centers = np.array([q[1][:2] for q in empty])
        diam = 2 * np.median([q[1][2] for q in empty])
        area = cv2.contourArea(cv2.convexHull(centers.astype("f")))
        lo = np.maximum(np.floor(np.min(centers, axis=0)).astype(int), 0)
        hi = np.ceil(np.max(centers, axis=0)).astype(int)
        table = gray[lo[1] : hi[1], lo[0] : hi[0]]
        if area < 3 * diam**2 or table.size == 0 or np.std(table) < 24:
            empty = []
    if len(empty) >= 3:
        for s, p, poly in empty:
            rest = [
                q
                for _, q, _ in empty
                if np.linalg.norm(q[:2] - p[:2]) > q[2] + p[2]
                and 0.56 < q[2] / p[2] < 1.8
                and abs(q[3] / q[2] - p[3] / p[2]) < 0.29
            ]
            if len(rest) < 2:
                continue
            # Similar bright empty dishes distributed around a textured central region.
            vec = np.array(rest)[:, :2] - p[:2]
            vec = vec / np.linalg.norm(vec, axis=1)[:, None]
            if np.min(vec @ vec.T) < 0.70:
                out.append((s + 4.0, poly, p))
    blocked = []
    for s, p, poly in sorted(food, reverse=True, key=lambda r: r[0]):
        if any(np.linalg.norm(p[:2] - q[:2]) < max(p[2], q[2]) for _, _, q in out):
            continue
        # Choose the strongest physical rim before deciding whether it is flat.
        # A rejected bowl cannot become a plate via a weak displaced contour.
        if any(np.linalg.norm(p[:2] - q[:2]) < max(p[2], q[2]) for q in blocked):
            continue
        blocked.append(p)
        if flat_lip(gray, poly):
            out.append((s, poly, p))
    return [(s, f) for s, f, _ in out]


def flat_lip(g, poly):
    # Inspect the mid-outer band in normalized ellipse coordinates.
    d = np.array(poly)
    center = d.mean(0)
    x = np.cos(angles)[:, None] * (d[0] - center) + np.sin(angles)[:, None] * (
        d[3] - center
    )
    rs = np.arange(0.1, 1.41, 0.05)[:, None, None]
    xy = (center + rs * x - 0.5).astype("f")
    z = cv2.remap(
        g, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(float)
    c = np.median(z[14:17])
    bottom = x[:, 1] > np.max(x[:, 1]) * 0.6
    top = x[:, 1] < np.min(x[:, 1]) * 0.6
    if not bottom.any() or not top.any():
        return False
    cavity = np.median(z[13:17, top]) - np.median(z[13:17, bottom])
    sc = np.mean(z[15:18] - z[11:14])
    # Deep bowls have a narrow outer stripe, substantial radial shading,
    # or an asymmetric exposed wall. Reject dark annuli around the object.
    # A real lip has a sustained edge. Reject a flat graphic and a bare metal lid
    # when there is little interior structure and a second strong rim outside it.
    contact = np.max(abs(np.diff(z[17:21], axis=0)), axis=0)
    textured = np.ptp(z[9:15], axis=0) > 32
    outer_ring = abs(z[20] - z[22]) > 25
    return (
        (contact > 12).mean() >= 2 / 3
        and (textured.mean() >= 2 / 3 or outer_ring.mean() < 1 / 3)
        and c >= 165
        and abs(cavity) < 50
        and 3 < sc < 42
        and np.std(z[:10]) >= 23
        and np.mean(z[20:24, bottom]) > 25
        and np.mean(z[20:24, top]) > 25
    )


def table(gray, plates):
    """Find an exposed round support outside a group of separate place settings."""
    if len(plates) < 3:
        return None
    z = np.array(plates)
    mid = z.mean(1)
    u = mid.mean(0)
    # Estimate foreshortening from the dishes and allow for modest perspective.
    ratio = np.median(np.ptp(z[:, :, 1], 1) / np.ptp(z[:, :, 0], 1))
    rad = np.median(np.ptp(z[:, :, 0], 1)) * 0.5
    if rad < 3 or not 0.42 < ratio < 1.2:
        return None
    delta = np.mgrid[-2:3, -2:3, -2:3].reshape(3, -1).T * 0.18
    center = u + delta[:, :2] * rad
    squash = ratio * (1 + delta[:, 2] * 0.5)
    uv = z.reshape(-1, 2) - center[:, None, :]
    r = np.hypot(uv[:, :, 0], uv[:, :, 1] / squash[:, None]).max(1)
    if np.min(r) > max(gray.shape) * 0.75:
        return None
    n = 9
    angles = np.arange(96) * np.pi / 48
    width = (r[:, None] + np.linspace(-0.09, 1.05, n) * rad).ravel()
    origin = center.repeat(n, axis=0)
    dy = squash.repeat(n)[:, None] * np.sin(angles)
    dx = np.cos(angles)
    # Search for a narrow transition that continues along the projected perimeter.
    margins = np.array([-2.8, -1, 1, 2.8])[:, None, None] * max(0.85, 0.09 * rad)
    dist = width[:, None] + margins
    x = origin[:, 0, None] + dist * dx
    y = origin[:, 1, None] + dist * dy
    g = (
        cv2.remap(
            gray,
            (x - 0.5).astype("f").reshape(-1, 96),
            (y - 0.5).astype("f").reshape(-1, 96),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .astype("f")
        .reshape(x.shape)
    )
    valid = (
        (x[-1] > 0) & (x[-1] < gray.shape[1]) & (y[-1] > 0) & (y[-1] < gray.shape[0])
    )
    inner, border, outer = np.abs(np.diff(g, axis=0))
    strength = border / (border + 0.45 * (inner + outer) + 10)
    score = (strength * valid).mean(1)
    k = np.argmax(score)
    visible = valid[k]
    supported = np.count_nonzero((strength[k] > 0.42) & visible)
    if score[k] < 0.27 or supported < 30:
        return None
    q = origin[k] + np.column_stack((dx[::8], dy[k, ::8])) * width[k]
    return float(score[k]), np.clip(q, 0, gray.shape[::-1])
